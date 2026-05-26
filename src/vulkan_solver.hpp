/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  Vulkan Phase 0: Solver Infrastructure
  - VulkanComputeContext: Instance/Device/Queue/CommandPool
  - LduToCsrConverter: LDU → CSR matrix format conversion
  - FaceColoring: Graph coloring for zero-atomic SpMV (Plan B)
  - VkBuffer: Storage buffer management
  - VulkanSpMV: GPU sparse matrix-vector multiply

  Build dependencies: Vulkan SDK (VULKAN_SDK environment variable)
  Shader workflow:  .comp (GLSL) → glslc → .spv (SPIR-V) → embed via xxd

\*---------------------------------------------------------------------------*/

// ============================================================================
// CRITICAL: These definitions MUST be OUTSIDE the Foam_VulkanSolver_H guard.
//
// Problem: Foam_VulkanSolver_H can be pre-defined in the compiler namespace
// (e.g., via PCH, unity build, or prior compilation state). When that happens,
// the outer #ifndef Foam_VulkanSolver_H (line 20) evaluates to FALSE and the
// ENTIRE file content is skipped, leaving VulkanBufferWrapper undefined.
//
// Solution: Place the class definition + its required macros BEFORE the outer
// include guard. The class itself has a Foam_VulkanSolver_CLASS secondary guard
// (see below), so it is defined exactly once regardless of include order.
//
// Include chain: vulkanSolver.H → vulkanStandalone.H → vulkanSolver.H
//   1st pass : class defined → Foam_VulkanSolver_CLASS set → includes vulkanStandalone.H
//   2nd pass : Foam_VulkanSolver_CLASS already set → class skipped (correct!)
// ============================================================================

// ============================================================================
// Buffer type macros — required by VulkanBufferWrapper class below.
// These are preprocessor-only (no types needed), safe to define anytime.
// ============================================================================
    #define VK_BUFFER_IS_NATIVE 1
    #define VK_BUFFER_RAW_TYPE VkBuffer_T*
    #define VK_BUFFER_TO_HANDLE(buf) (buf)
#elif defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    #define VK_BUFFER_IS_NATIVE 1
    #define VK_BUFFER_RAW_TYPE VkBuffer_T*
    #define VK_BUFFER_TO_HANDLE(buf) (buf)

// ============================================================================
// Cross-platform compatibility: define VK_BUFFER_CLASS_NAME so that any header
// that #includes vulkanSolver.H can use it unconditionally.
// ============================================================================
#ifdef _WIN32
    #define VK_BUFFER_CLASS_NAME VulkanBufferWrapper
#else
    #define VK_BUFFER_CLASS_NAME VkBuffer
#endif

// Provide type stubs (scalar, vector, etc.) + vulkan.h for VULKAN_STANDALONE.
// Must come BEFORE the class definition below since the class uses VkDevice,
// VkBuffer_T*, VkResult, VK_NULL_HANDLE (all from vulkan.h). In legacy mode (removed)
// this is a no-op because the outer guard (#ifndef Foam_VulkanSolver_H) is not
// entered on the first pass (class is defined above the guard anyway).
// The vulkanStandalone.H include is safe here — its own include guards prevent
// infinite recursion (Foam_VulkanSolver_CLASS is set before vulkanStandalone.H
// includes vulkanSolver.H again).
#ifdef VULKAN_STANDALONE
    #include "vulkan_standalone.hpp"
    #include "vulkan_compute_context.hpp"
#endif

// vulkan.h — MUST come before the VulkanBufferWrapper class definition.
// In VULKAN_STANDALONE mode, vulkanComputeContext.H above includes it.
// In legacy mode (removed), we include it here unconditionally (before the class).
// This ensures VkDevice, VkBuffer_T*, etc. are always available for the class.
#ifdef VK_USE_PLATFORM_WIN32_KHR
    #define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>
#include <vector>
#include <cstddef>

/*---------------------------------------------------------------------------*\
                        Class VkBuffer Declaration
\*---------------------------------------------------------------------------*/

// Secondary guard: prevents re-definition if this header is included multiple
// times (e.g., from vulkanStandalone.H → vulkanSolver.H chain).
#ifndef Foam_VulkanSolver_CLASS
#define Foam_VulkanSolver_CLASS

// On Linux, VkBuffer from vulkan.h is typedef'd to VkBuffer_T*
// Our wrapper class cannot also be named VkBuffer, so we use a different name
class VK_BUFFER_CLASS_NAME
{
    VkDevice        device_;        // Owning device (needed for destroy)
    VkBuffer_T*     buffer_;        // Actual Vulkan buffer handle (use VkBuffer_T* to avoid typedef conflict)
    VkDeviceMemory  memory_;
    VkDeviceSize    size_;
    VkBufferUsageFlags usage_;
    bool            valid_;
    void*           mappedPtr_;

public:

    // Construct from nullptr
    VK_BUFFER_CLASS_NAME(std::nullptr_t) noexcept
        : buffer_(VK_NULL_HANDLE),
          memory_(VK_NULL_HANDLE),
          size_(0),
          device_(VK_NULL_HANDLE),
          usage_(0),
          valid_(false),
          mappedPtr_(nullptr)
    {}

    // Implicit construct from raw VkBuffer_T* (needed for VULKAN_STANDALONE
    // where many functions still use VK_BUFFER_RAW_TYPE = VkBuffer_T* as params)
    VK_BUFFER_CLASS_NAME(VK_BUFFER_RAW_TYPE raw) noexcept
        : buffer_(raw),
          memory_(VK_NULL_HANDLE),
          size_(0),
          device_(VK_NULL_HANDLE),
          usage_(0),
          valid_(raw != VK_NULL_HANDLE),
          mappedPtr_(nullptr)
    {}

    VK_BUFFER_CLASS_NAME();
    ~VK_BUFFER_CLASS_NAME();       // Calls destroy()

    // Copyable (copies the handle, not ownership)
    VK_BUFFER_CLASS_NAME(const VK_BUFFER_CLASS_NAME& other) noexcept
        : buffer_(other.buffer_),
          memory_(other.memory_),
          size_(other.size_),
          device_(other.device_),
          usage_(other.usage_),
          valid_(other.valid_),
          mappedPtr_(nullptr)  // Don't copy mapped pointer
    {}

    VK_BUFFER_CLASS_NAME& operator=(const VK_BUFFER_CLASS_NAME& other) noexcept
    {
        if (this != &other)
        {
            // Destroy existing resources if we own them
            if (valid_ && mappedPtr_ == nullptr)
            {
                // We don't destroy here because we can't track ownership
                // Caller must call destroy() before overwriting
            }
            buffer_ = other.buffer_;
            memory_ = other.memory_;
            size_ = other.size_;
            device_ = other.device_;
            usage_ = other.usage_;
            valid_ = other.valid_;
            mappedPtr_ = nullptr;
        }
        return *this;
    }

    // Move-constructable
    VK_BUFFER_CLASS_NAME(VK_BUFFER_CLASS_NAME&& other) noexcept
        : buffer_(other.buffer_),
          memory_(other.memory_),
          size_(other.size_),
          device_(other.device_),
          usage_(other.usage_),
          valid_(other.valid_),
          mappedPtr_(other.mappedPtr_)
    {
        // Reset source
        other.buffer_ = VK_NULL_HANDLE;
        other.memory_ = VK_NULL_HANDLE;
        other.size_ = 0;
        other.device_ = VK_NULL_HANDLE;
        other.usage_ = 0;
        other.valid_ = false;
        other.mappedPtr_ = nullptr;
    }

    VK_BUFFER_CLASS_NAME& operator=(VK_BUFFER_CLASS_NAME&& other) noexcept
    {
        if (this != &other)
        {
            // Destroy current resources
            if (valid_ && mappedPtr_)
                unmap();
            if (valid_)
                destroy();
            // Steal
            buffer_ = other.buffer_;
            memory_ = other.memory_;
            size_ = other.size_;
            device_ = other.device_;
            usage_ = other.usage_;
            valid_ = other.valid_;
            mappedPtr_ = other.mappedPtr_;
            // Reset source
            other.buffer_ = VK_NULL_HANDLE;
            other.memory_ = VK_NULL_HANDLE;
            other.size_ = 0;
            other.device_ = VK_NULL_HANDLE;
            other.usage_ = 0;
            other.valid_ = false;
            other.mappedPtr_ = nullptr;
        }
        return *this;
    }

    // Explicit conversion to bool (needed for if(buf))
    explicit operator bool() const noexcept { return valid_; }

    // Accessors
    VkBuffer_T*   raw()       const { return buffer_; }
    VkDevice      device()    const { return device_; }
    VkDeviceMemory memory()    const { return memory_; }
    VkDeviceSize  size()      const { return size_; }
    void*         mappedPtr() const { return mappedPtr_; }
    bool          isValid()   const { return valid_; }

    bool create
    (
        VkDevice            device,
        VkDeviceSize        size,
        VkBufferUsageFlags  usage,
        VkMemoryPropertyFlags memProps = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    );

    bool destroy();

    bool upload(const void* data, VkDeviceSize size, VkDeviceSize offset = 0);

    bool download(void* data, VkDeviceSize size, VkDeviceSize offset = 0);

    bool flush(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);
    bool invalidate(VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);

    // Map/unmap memory for CPU access
    void* map(VkDeviceSize offset, VkDeviceSize size);
    void  unmap();

    // Binding and allocation helpers (called internally by create())
    bool bindMemory(VkDeviceMemory memory, VkDeviceSize offset);

    // For debugging / info
    void printInfo() const;

    // Host-visible staging buffer helper
    bool createStaging(VkDeviceSize size);
    VkBuffer_T* stagingBuffer() const;

    // Assignment from nullptr (for buf = VK_NULL_HANDLE)
    VK_BUFFER_CLASS_NAME& operator=(std::nullptr_t) { buffer_ = nullptr; valid_ = false; return *this; }

    // Implicit conversion to native VkBuffer (VkBuffer_T*) for API calls
    operator VkBuffer_T*() const { return buffer_; }

    // Call vkCreateBuffer with a VulkanBufferWrapper& output parameter.
    // Usage: vkCreateBuffer(dev, &info, nullptr, wrapper);
    // (wrapper.buffer_ is passed as the VkBuffer* output argument)
    friend VkResult vkCreateBuffer
    (
        VkDevice                            device,
        const VkBufferCreateInfo*            pCreateInfo,
        const VkAllocationCallbacks*        pAllocator,
        VK_BUFFER_CLASS_NAME*               pBuffer
    )
    {
        return ::vkCreateBuffer(device, pCreateInfo, pAllocator,
                                const_cast<VkBuffer_T**>(&pBuffer->buffer_));
    }
};

// Note: we intentionally do NOT provide a file-scope typedef that shadows
// vulkan.h's global VkBuffer (typedef struct VkBuffer_T* VkBuffer). Code that
// needs our wrapper should use VK_BUFFER_CLASS_NAME or Foam::VkBuffer explicitly.
// The Foam::VkBuffer alias is provided inside namespace Foam below.

// Backward-compatible alias: within Foam namespace, VkBuffer = our wrapper class.
namespace Foam {
    typedef VK_BUFFER_CLASS_NAME VkBuffer;
}

#endif  // Foam_VulkanSolver_CLASS

// ============================================================================
// OUTER INCLUDE GUARD — protects the remaining content (VulkanSpMV, etc.)
// NOTE: This guard is SEPARATE from the class above. The class is defined
// unconditionally (before this guard) so it is always available. This guard
// only protects the rest of the header (lines after the class) from duplicate
// inclusion. If Foam_VulkanSolver_H is pre-defined, the VulkanSpMV etc.
// content below is skipped — which is intentional, only the class is needed.
// ============================================================================
#ifndef Foam_VulkanSolver_H
#define Foam_VulkanSolver_H

// ============================================================================
// standard library headers: only needed in legacy mode (removed) (non-VULKAN_STANDALONE).
// Must come BEFORE <vulkan/vulkan.h> to prevent MinGW GCC's <regex> header
// from shadowing Foam::vector with std::vector.
// ============================================================================

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
            Template Class LduToCsrConverter Declaration
\*---------------------------------------------------------------------------*/

// Removed legacy: LDU Matrix → CSR converter

    // Upload psi vector to GPU (call before multiplySync)
    // Float version for GPU solver use (also used in standalone mode where scalar=float)
    bool uploadPsi(const float* psi, label nCells);

    // Compute Apsi = A * psi (GPU dispatch, blocking)
    // Plan B: iterate color groups, zero Apsi, dispatch per color
    bool multiplySync
    (
        const scalar* psi,
        scalar*       Apsi,
        label          nCells
    );

    // Non-blocking version (uploads psi, dispatches, returns immediately)
    bool multiply
    (
        const scalar* psi,
        scalar*       Apsi,
        label          nCells
    );

    // Compute Apsi = A * psi (GPU dispatch only, result stays in bufApsi_)
    // Caller can access result via getApsiBuf()
    bool multiplyGpu(const scalar* psi, label nCells);

    // Upload psi and compute A*psi on GPU, no download
    // Same as multiplyGpu, but assumes psi already uploaded
    bool multiplyGpuDirect(label nCells);

    // Record SpMV into external command buffer (no submit)
    // Batches all color groups into one cmd with barriers between colors.
    // If clearBefore=true, adds fillBuffer(0) + barrier before dispatching.
    // Prerequisites: bufPsi_ uploaded by caller.
    bool multiplyInto
    (
        VkCommandBuffer cmd,
        label nCells,
        bool clearBefore = true
    );

    // Download Apsi from GPU to host
    bool downloadApsi(scalar* Apsi, label nCells);

    // Zero the Apsi buffer on GPU (call before each multiplySync)
    bool clearApsi(label nCells);

    bool isValid() const { return initialized_; }

    // Buffer accessors (for chaining GPU operations without downloading)
    VkBuffer_T* getPsiBuf()    const { return bufPsi_.handle(); }
    VkBuffer_T* getApsiBuf()   const { return bufApsi_.handle(); }
    VkBuffer_T* getDiagBuf()   const { return bufValues_.handle(); } // values buffer stores [lower, upper, ...] pairs; diag needs separate upload
    // Note: for preconditioner, caller must upload diag separately via uploadDiag()

    void printInfo() const;

private:

    // Dispatch SpMV kernel over all color groups
    // Prerequisites: bufPsi_ uploaded, bufApsi_ cleared
    bool dispatchMultiply(label nCells);

    bool loadSpv(const char* filePath, VkShaderModule* outModule);
    bool createDescriptorSet();
    bool createPipeline();
    void destroy();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
// Inline template implementations: LduToCsrConverter
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

template<class Type, class DType, class LUType>
typename LduToCsrConverter<Type, DType, LUType>::CsrMatrix
LduToCsrConverter<Type, DType, LUType>::build
(
    const LduMatrix<Type, DType, LUType>& mat
)
{
    CsrMatrix csr;
    const label nCells = mat.diag().size();
    const label nFaces = mat.upper().size();

    csr.nCells    = nCells;
    csr.nNonZeros = 2 * nFaces;  // Two CSR entries per internal face
    csr.values.resize(csr.nNonZeros);
    csr.colIdx.resize(csr.nNonZeros);
    csr.rowPtr.resize(nCells + 1, 0);

    const label* __restrict__ uPtr = mat.mesh().lduAddr().upperAddr().begin();
    const label* __restrict__ lPtr = mat.mesh().lduAddr().lowerAddr().begin();

    // Count entries per CSR row
    for (label face = 0; face < nFaces; face++)
    {
        csr.rowPtr[uPtr[face]]++;
        csr.rowPtr[lPtr[face]]++;
    }

    // Prefix sum → rowPtr (exclusive scan)
    label running = 0;
    for (label cell = 0; cell < nCells; cell++)
    {
        label old = csr.rowPtr[cell];
        csr.rowPtr[cell] = running;
        running += old;
    }
    csr.rowPtr[nCells] = running;  // Must equal 2*nFaces

    // Fill values[] and colIdx[]; also record face→CSR entry mapping.
    List<label> nextFree(nCells, 0);
    for (label cell = 0; cell < nCells; cell++)
        nextFree[cell] = csr.rowPtr[cell];

    const LUType* __restrict__ upperPtr = mat.upper().begin();
    const LUType* __restrict__ lowerPtr = mat.lower().begin();

    for (label face = 0; face < nFaces; face++)
    {
        label c0 = uPtr[face];
        label c1 = lPtr[face];

        // Entry for lower[face] contribution: Apsi[c0] += lower * psi[c1]
        label idx0 = nextFree[c0]++;
        csr.values[idx0] = lowerPtr[face];
        csr.colIdx[idx0] = c1;

        // Entry for upper[face] contribution: Apsi[c1] += upper * psi[c0]
        label idx1 = nextFree[c1]++;
        csr.values[idx1] = upperPtr[face];
        csr.colIdx[idx1] = c0;
    }

    return csr;
}


template<class Type, class DType, class LUType>
typename LduToCsrConverter<Type, DType, LUType>::CsrAddressing
LduToCsrConverter<Type, DType, LUType>::buildAddressing
(
    const lduAddressing& addr,
    const CsrMatrix&      csr
)
{
    CsrAddressing ca;
    const label nFaces = addr.upperAddr().size();
    const label nCells = csr.nCells;

    const label* __restrict__ uPtr = addr.upperAddr().begin();
    const label* __restrict__ lPtr = addr.lowerAddr().begin();

    ca.ownerCell.resize(nFaces);
    ca.neighborCell.resize(nFaces);
    for (label face = 0; face < nFaces; face++)
    {
        ca.ownerCell[face]   = uPtr[face];
        ca.neighborCell[face] = lPtr[face];
    }

    // Reconstruct face → CSR entry mapping (must match build())
    List<label> nextFree(nCells, 0);
    for (label cell = 0; cell < nCells; cell++)
        nextFree[cell] = csr.rowPtr[cell];

    ca.faceToCsrLower.resize(nFaces);
    ca.faceToCsrUpper.resize(nFaces);

    for (label face = 0; face < nFaces; face++)
    {
        label c0 = uPtr[face];
        label c1 = lPtr[face];
        ca.faceToCsrLower[face] = nextFree[c0]++;
        ca.faceToCsrUpper[face] = nextFree[c1]++;
    }

    // Run face coloring (Plan B — zero atomic overhead)
    // Create temporary labelLists from raw pointers
    labelList uAddrList(nFaces);
    labelList lAddrList(nFaces);
    for (label face = 0; face < nFaces; face++)
    {
        uAddrList[face] = uPtr[face];
        lAddrList[face] = lPtr[face];
    }
    FaceColoring::Result coloring =
        FaceColoring::color(uAddrList, lAddrList, nFaces, nCells);

    ca.nColors    = coloring.nColors;
    ca.colorGroups = coloring.colorGroups;

    return ca;
}


// Explicit template instantiation for scalar (the most common case)
// Note: This declaration may need to be in the .C file, not here
// extern template class LduToCsrConverter<scalar, scalar, scalar>;

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
