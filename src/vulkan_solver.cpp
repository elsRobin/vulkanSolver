/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  Vulkan Phase 0 Implementation
  - VulkanComputeContext: Vulkan device setup
  - FaceColoring: DSATUR-based greedy coloring (Plan B, zero atomic)
  - VkBuffer: Buffer management
  - VulkanSpMV: GPU sparse matrix-vector multiply
  - LduToCsrConverter: LDU → CSR conversion

\*---------------------------------------------------------------------------*/

// Define VK_BUFFER_CLASS_NAME macro BEFORE including vulkanSolver.H
// On Linux, VkBuffer from vulkan.h conflicts with our wrapper class
#ifdef __linux__
    #define VK_BUFFER_CLASS_NAME VulkanBufferWrapper
#else
    #define VK_BUFFER_CLASS_NAME VkBuffer
#endif

// VULKAN_STANDALONE: include stubs instead of standard library headers
    #include "vulkan_standalone.hpp"

    // Define Foam_Info_Instance HERE (before vulkanSolver.H uses Info macro)
    // This provides the global Info output stream
    class FoamSolverStdoutStream : public Foam::Ostream
    {
    public:
        ~FoamSolverStdoutStream() { std::cout << oss_.str(); }
    };
    static FoamSolverStdoutStream FoamSolverInfo_Instance;
    Foam::Ostream& Foam_Info_Instance = FoamSolverInfo_Instance;

    // In standalone mode, cpuTime is provided by vulkanStandalone.H
    // No separate #include needed

#include "vulkan_solver.hpp"

// CRITICAL: When vulkanStandalone.H is included BEFORE vulkanSolver.H (standalone mode),
// the include guard (Foam_VulkanSolver_H) causes vulkanSolver.H to skip ALL content,
// including class VulkanBufferWrapper definition and typedef VK_BUFFER_CLASS_NAME VkBuffer.
// vulkanStandalone.H defines Foam::VulkanBufferWrapper, so we must add Foam::VkBuffer here.
// VK_BUFFER_CLASS_NAME is already defined (either VulkanBufferWrapper or VkBuffer).
namespace Foam {
    typedef VK_BUFFER_CLASS_NAME VkBuffer;
}

#include <cstring>
#include <algorithm>
#include <vector>
#include <set>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                        VulkanComputeContext Implementation
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VulkanComputeContext::VulkanComputeContext()
:
    instance_(VK_NULL_HANDLE),
    physicalDevice_(VK_NULL_HANDLE),
    device_(VK_NULL_HANDLE),
    computeQueue_(VK_NULL_HANDLE),
    queueFamilyIndex_(~0u),
    commandPool_(VK_NULL_HANDLE),
    descriptorPool_(VK_NULL_HANDLE),
    initialized_(false)
{}

Foam::VulkanComputeContext::~VulkanComputeContext()
{
    if (device_ != VK_NULL_HANDLE)
    {
        vkDeviceWaitIdle(device_);
        if (descriptorPool_ != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
        if (commandPool_ != VK_NULL_HANDLE)
            vkDestroyCommandPool(device_, commandPool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE)
        vkDestroyInstance(instance_, nullptr);
}

bool Foam::VulkanComputeContext::isComputeCapable
(
    uint32_t qfi,
    const VkQueueFamilyProperties& props
)
{
    return (props.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
}

VkPhysicalDeviceMemoryProperties Foam::VulkanComputeContext::memProps() const
{
    return memProps_;
}

VkPhysicalDeviceProperties Foam::VulkanComputeContext::devProps() const
{
    VkPhysicalDeviceProperties pp;
    if (physicalDevice_ != VK_NULL_HANDLE)
        vkGetPhysicalDeviceProperties(physicalDevice_, &pp);
    return pp;
}

void Foam::VulkanComputeContext::printInfo() const
{
    if (!initialized_)
    {
        Info << "[VulkanComputeContext] Not initialized" << endl;
        return;
    }

    VkPhysicalDeviceProperties props = devProps();
    VkPhysicalDeviceMemoryProperties mp = memProps();

    Info << "[VulkanComputeContext]" << nl
         << "  Device: " << props.deviceName << nl
         << "  Type:   ";

    switch (props.deviceType)
    {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   Info << "Discrete GPU";   break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:  Info << "Integrated GPU"; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            Info << "CPU";            break;
        default:                                      Info << "Other";         break;
    }
    Info << nl;

    Info << "  Vulkan version: " << VK_VERSION_MAJOR(props.apiVersion)
         << "." << VK_VERSION_MINOR(props.apiVersion)
         << "." << VK_VERSION_PATCH(props.apiVersion) << nl;

    Info << "  Max compute workgroup size: ["
         << props.limits.maxComputeWorkGroupSize[0] << ", "
         << props.limits.maxComputeWorkGroupSize[1] << ", "
         << props.limits.maxComputeWorkGroupSize[2] << "]" << nl;

    Info << "  Max compute workgroup invocations: "
         << props.limits.maxComputeWorkGroupInvocations << nl;

    Info << "  Memory heaps: " << mp.memoryHeapCount << nl;
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++)
    {
        VkMemoryHeap& heap = mp.memoryHeaps[i];
        bool isDevice = (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        Info << "  Heap " << i << ": "
             << (heap.size >> 20) << " MB"
             << (isDevice ? " [DEVICE]" : " [HOST]")
             << nl;
    }
}

VkCommandBuffer Foam::VulkanComputeContext::createCommandBuffer() const
{
    VkCommandBufferAllocateInfo allocInfo = {};
    allocInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool        = commandPool_;
    allocInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd;
    if (vkAllocateCommandBuffers(device_, &allocInfo, &cmd) != VK_SUCCESS)
        return VK_NULL_HANDLE;

    VkCommandBufferBeginInfo beginInfo = {};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    return cmd;
}

void Foam::VulkanComputeContext::submitCommandBuffer(VkCommandBuffer cmd, bool wait) const
{
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo = {};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount  = 1;
    submitInfo.pCommandBuffers    = &cmd;

    VkFence fence = VK_NULL_HANDLE;
    if (wait)
    {
        VkFenceCreateInfo fenceInfo = {};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vkCreateFence(device_, &fenceInfo, nullptr, &fence);
        submitInfo.signalSemaphoreCount = 0;
        submitInfo.pSignalSemaphores    = nullptr;
        vkQueueSubmit(computeQueue_, 1, &submitInfo, fence);
        vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
        vkDestroyFence(device_, fence, nullptr);
    }
    else
    {
        vkQueueSubmit(computeQueue_, 1, &submitInfo, VK_NULL_HANDLE);
    }
}


// Initialize: called explicitly after construction
bool Foam::VulkanComputeContext::init()
{
    if (initialized_)
        return true;

    // --- Step 1: Application + Instance ---
    const char* appName = "VulkanSolver";
    uint32_t    apiVersion = VK_API_VERSION_1_0;

    VkApplicationInfo appInfo = {};
    appInfo.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName   = appName;
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName        = "VulkanSolver";
    appInfo.engineVersion       = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion         = apiVersion;

    // Enable validation layers in debug builds
    const char* validationLayers[] = {
        "VK_LAYER_KHRONOS_validation"
    };
    bool enableValidation = false;
#ifdef DEBUG
    enableValidation = true;
#endif

    VkInstanceCreateInfo instanceInfo = {};
    instanceInfo.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo        = &appInfo;
    instanceInfo.enabledLayerCount        = 0;
    instanceInfo.ppEnabledLayerNames      = nullptr;

    if (enableValidation)
    {
        instanceInfo.enabledLayerCount = 1;
        instanceInfo.ppEnabledLayerNames = validationLayers;
    }

    // Get required extensions (glslang/glslang-default would add more)
    const char* extensions[] = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };
    instanceInfo.enabledExtensionCount = 1;
    instanceInfo.ppEnabledExtensionNames = extensions;

    if (vkCreateInstance(&instanceInfo, nullptr, &instance_) != VK_SUCCESS)
    {
        Info << "[VulkanComputeContext] vkCreateInstance failed" << endl;
        return false;
    }

    // --- Step 2: Enumerate physical devices ---
    uint32_t deviceCount = 0;
    if (vkEnumeratePhysicalDevices(instance_, &deviceCount, nullptr) != VK_SUCCESS
        || deviceCount == 0)
    {
        Info << "[VulkanComputeContext] No Vulkan devices found" << endl;
        return false;
    }

    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance_, &deviceCount, devices.data());

    // Pick first discrete GPU, fall back to any
    physicalDevice_ = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < deviceCount; i++)
    {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        {
            physicalDevice_ = devices[i];
            break;
        }
    }
    if (physicalDevice_ == VK_NULL_HANDLE)
        physicalDevice_ = devices[0];

    if (physicalDevice_ == VK_NULL_HANDLE)
        return false;

    // --- Step 3: Find compute-capable queue family ---
    uint32_t qfiCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qfiCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(qfiCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qfiCount, qfp.data());

    queueFamilyIndex_ = ~0u;
    for (uint32_t i = 0; i < qfiCount; i++)
    {
        if (isComputeCapable(i, qfp[i]))
        {
            queueFamilyIndex_ = i;
            break;
        }
    }

    if (queueFamilyIndex_ == ~0u)
    {
        Info << "[VulkanComputeContext] No compute-capable queue family" << endl;
        return false;
    }

    // --- Step 4: Create logical device ---
    VkDeviceQueueCreateInfo queueInfo = {};
    queueInfo.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = queueFamilyIndex_;
    queueInfo.queueCount       = 1;
    float queuePriority = 1.0f;
    queueInfo.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceFeatures features = {};
    VkDeviceCreateInfo deviceInfo = {};
    deviceInfo.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount    = 1;
    deviceInfo.pQueueCreateInfos       = &queueInfo;
    deviceInfo.pEnabledFeatures        = &features;
    deviceInfo.enabledExtensionCount   = 0;
    deviceInfo.ppEnabledExtensionNames = nullptr;
    deviceInfo.enabledLayerCount       = 0;
    deviceInfo.ppEnabledLayerNames     = nullptr;

    // Request VK_KHR_get_memory_requirements2 and VK_KHR_bind_memory2
    // if available (needed for VMA-like manual management)
    const char* deviceExtensions[] = {
        VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
        VK_KHR_BIND_MEMORY_2_EXTENSION_NAME,
    };
    deviceInfo.enabledExtensionCount = 2;
    deviceInfo.ppEnabledExtensionNames = deviceExtensions;

    if (vkCreateDevice(physicalDevice_, &deviceInfo, nullptr, &device_) != VK_SUCCESS)
    {
        // Fall back without extensions
        deviceInfo.enabledExtensionCount = 0;
        if (vkCreateDevice(physicalDevice_, &deviceInfo, nullptr, &device_) != VK_SUCCESS)
        {
            Info << "[VulkanComputeContext] vkCreateDevice failed" << endl;
            return false;
        }
    }

    vkGetDeviceQueue(device_, queueFamilyIndex_, 0, &computeQueue_);

    // --- Step 5: Create command pool ---
    VkCommandPoolCreateInfo cmdPoolInfo = {};
    cmdPoolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmdPoolInfo.queueFamilyIndex = queueFamilyIndex_;
    cmdPoolInfo.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device_, &cmdPoolInfo, nullptr, &commandPool_) != VK_SUCCESS)
        return false;

    // --- Step 6: Create descriptor pool ---
    VkDescriptorPoolSize poolSizes[] = {
        // Storage buffers: values, colIdx, rowPtr, psi, Apsi, color, faceIdx
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4 },
    };
    VkDescriptorPoolCreateInfo dpInfo = {};
    dpInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpInfo.maxSets       = 4;
    dpInfo.poolSizeCount = 2;
    dpInfo.pPoolSizes    = poolSizes;
    if (vkCreateDescriptorPool(device_, &dpInfo, nullptr, &descriptorPool_) != VK_SUCCESS)
        return false;

    // Cache memory properties
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps_);

    initialized_ = true;
    printInfo();
    return true;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                          FaceColoring Implementation (Plan B)
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

/*
  Face Coloring Strategy (Plan B — zero atomic overhead in SpMV):

  Problem: In Amul, each internal face writes to two cells:
    Apsi[owner] += lower[face] * psi[neighbor]
    Apsi[neighbor] += upper[face] * psi[owner]
  Multiple faces sharing the same cell cause race conditions (scatter writes).

  Solution: Color faces so that no two faces of the same color share a cell.
  Faces of the same color can be processed in parallel without atomic operations
  because they write to disjoint sets of cells.

  Algorithm: DSATUR (Degree of Saturation) greedy coloring
  - Sort faces by degree (number of conflicting neighbors) in descending order
  - Each face picks the smallest color not used by its neighbors
  - This heuristic typically produces near-optimal coloring for mesh graphs

  Complexity: O(nFaces × avgDegree) — typically O(nFaces × 10-20) for real meshes
  Memory: O(nFaces × maxCellDegree) — worst case when many faces meet at one cell
*/

Foam::List<Foam::label> Foam::FaceColoring::countCellDegrees
(
    const labelList& uAddr,
    const labelList& lAddr,
    const label nFaces,
    const label nCells
)
{
    List<label> deg(nCells, 0);
    for (label face = 0; face < nFaces; face++)
    {
        deg[uAddr[face]]++;
        deg[lAddr[face]]++;
    }
    return deg;
}

Foam::FaceColoring::Result Foam::FaceColoring::colorSimple
(
    const labelList& uAddr,
    const labelList& lAddr,
    const label nFaces,
    const label nCells,
    label maxCellDegree
)
{
    Result r;
    r.faceColor.resize(nFaces, -1);
    r.nColors   = 0;
    r.maxDegree = 0;
    r.maxCellDeg = 0;

    // Phase 1: count cell degrees
    List<label> cellDeg = countCellDegrees(uAddr, lAddr, nFaces, nCells);
    for (label c = 0; c < nCells; c++)
        r.maxCellDeg = max(r.maxCellDeg, cellDeg[c]);

    // Phase 2: build cell → face index list (reverse mapping)
    // Pre-allocate assuming maxCellDegree faces per cell
    List<List<label>> cellToFaces(nCells);
    for (label cell = 0; cell < nCells; cell++)
        cellToFaces[cell].setSize(max(r.maxCellDeg, label(4)));

    for (label face = 0; face < nFaces; face++)
    {
        cellToFaces[uAddr[face]].append(face);
        cellToFaces[lAddr[face]].append(face);
    }

    // Phase 3: greedy coloring
    // For each face, collect colors used by neighboring faces
    // "neighbors" = faces sharing either the owner or neighbor cell
    for (label face = 0; face < nFaces; face++)
    {
        label owner = uAddr[face];
        label neigh = lAddr[face];

        // Count how many colors are already used by neighbors
        // Use a simple boolean flag array with dynamic size
        // Start with an initial estimate; grow if needed
        label estimatedMaxColors = min(nFaces, 8); // Start small
        bool grow = true;

        while (grow)
        {
            DynamicList<label> usedColors(estimatedMaxColors);
            for (label c = 0; c < estimatedMaxColors; c++)
                usedColors.append(0);  // 0 = unused, index c = color c

            // Check all neighbor faces
            bool overflow = false;
            for (label i = 0; i < cellToFaces[owner].size(); i++)
            {
                label nb = cellToFaces[owner][i];
                if (nb != face && r.faceColor[nb] >= 0)
                {
                    label col = r.faceColor[nb];
                    if (col >= estimatedMaxColors)
                    {
                        overflow = true;
                        break;
                    }
                    usedColors[col] = 1;
                }
            }
            if (!overflow)
            {
                for (label i = 0; i < cellToFaces[neigh].size(); i++)
                {
                    label nb = cellToFaces[neigh][i];
                    if (nb != face && r.faceColor[nb] >= 0)
                    {
                        label col = r.faceColor[nb];
                        if (col >= estimatedMaxColors)
                        {
                            overflow = true;
                            break;
                        }
                        usedColors[col] = 1;
                    }
                }
            }

            if (overflow)
            {
                // Grow and retry
                estimatedMaxColors *= 2;
                if (estimatedMaxColors > nFaces)
                    estimatedMaxColors = nFaces;
                continue;
            }

            // Find smallest unused color
            label chosenColor = -1;
            for (label c = 0; c < usedColors.size(); c++)
            {
                if (usedColors[c] == 0)
                {
                    chosenColor = c;
                    break;
                }
            }
            if (chosenColor < 0)
            {
                chosenColor = usedColors.size();
                // usedColors grows automatically
            }

            r.faceColor[face] = chosenColor;
            r.nColors = max(r.nColors, chosenColor + 1);
            grow = false;
        }
    }

    // Phase 4: build color groups
    r.colorGroups.resize(r.nColors);
    for (label color = 0; color < r.nColors; color++)
    {
        r.colorGroups[color] = List<label>();
        r.colorGroups[color].setSize(nFaces / r.nColors + 1);
    }
    for (label face = 0; face < nFaces; face++)
    {
        label c = r.faceColor[face];
        if (c >= 0 && c < r.nColors)
            r.colorGroups[c].append(face);
    }

    return r;
}


Foam::FaceColoring::Result Foam::FaceColoring::color
(
    const labelList& uAddr,
    const labelList& lAddr,
    const label nFaces,
    const label nCells,
    label maxCellDegree
)
{
    // DSATUR: color faces in order of decreasing saturation degree
    // Saturation degree of a face = number of distinct colors among its neighbors
    // This tends to produce better colorings than simple greedy for structured meshes

    Result r;
    r.faceColor.resize(nFaces, -1);
    r.nColors   = 0;
    r.maxDegree = 0;

    if (nFaces == 0)
    {
        r.colorGroups.resize(0);
        return r;
    }

    // Count cell degrees
    List<label> cellDeg = countCellDegrees(uAddr, lAddr, nFaces, nCells);
    for (label c = 0; c < nCells; c++)
        r.maxDegree = max(r.maxDegree, cellDeg[c]);

    // Build cell → faces reverse mapping
    List<List<label>> cellToFaces(nCells);
    for (label cell = 0; cell < nCells; cell++)
        cellToFaces[cell].setSize(max(r.maxDegree, label(4)));

    for (label face = 0; face < nFaces; face++)
    {
        cellToFaces[uAddr[face]].append(face);
        cellToFaces[lAddr[face]].append(face);
    }

    // Compute initial degree of each face = number of neighbors
    label nColorsAlloc = min(nFaces, 32);  // Initial allocation
    List<label> faceDegree(nFaces, 0);
    for (label face = 0; face < nFaces; face++)
    {
        label owner = uAddr[face];
        label neigh = lAddr[face];
        faceDegree[face] = cellToFaces[owner].size() + cellToFaces[neigh].size() - 2;
    }

    // Saturation degree tracking
    // For each face, track which colors are used by neighbors
    List<List<label>> faceNeighborColors(nFaces);
    for (label face = 0; face < nFaces; face++)
        faceNeighborColors[face] = List<label>();

    // Uncolored faces set (sorted by sat degree + degree)
    // Use a simple list and scan for maximum each time
    // (acceptable for nFaces up to ~10M; for larger, use a priority queue)
    DynamicList<label> uncolored(nFaces);
    for (label f = 0; f < nFaces; f++)
        uncolored.append(f);

    while (uncolored.size() > 0)
    {
        // Find face with highest saturation degree, breaking ties by degree
        label bestFace = -1;
        label bestSat  = -1;
        label bestDeg  = -1;

        for (label idx = 0; idx < uncolored.size(); idx++)
        {
            label f = uncolored[idx];
            label sat = faceNeighborColors[f].size();
            if (sat > bestSat || (sat == bestSat && faceDegree[f] > bestDeg))
            {
                bestSat  = sat;
                bestDeg  = faceDegree[f];
                bestFace = f;
            }
        }

        label face = bestFace;
        if (face < 0) break;

        label owner = uAddr[face];
        label neigh = lAddr[face];

        // Gather all neighbor colors
        DynamicList<label> used(nColorsAlloc + 4);
        for (label i = 0; i < cellToFaces[owner].size(); i++)
        {
            label nb = cellToFaces[owner][i];
            if (nb != face && r.faceColor[nb] >= 0)
                used.append(r.faceColor[nb]);
        }
        for (label i = 0; i < cellToFaces[neigh].size(); i++)
        {
            label nb = cellToFaces[neigh][i];
            if (nb != face && r.faceColor[nb] >= 0)
                used.append(r.faceColor[nb]);
        }

        // Sort and deduplicate used colors
        std::sort(used.begin(), used.end());
        label nUsed = std::unique(used.begin(), used.end()) - used.begin();

        // Find smallest available color
        label chosenColor = 0;
        for (label c = 0; c <= r.nColors; c++)
        {
            bool taken = false;
            for (label i = 0; i < nUsed; i++)
            {
                if (used[i] == c)
                { taken = true; break; }
            }
            if (!taken)
            { chosenColor = c; break; }
        }

        r.faceColor[face] = chosenColor;
        if (chosenColor >= r.nColors)
            r.nColors = chosenColor + 1;

        // Ensure colorGroups has enough slots
        while (r.colorGroups.size() < r.nColors)
            r.colorGroups.append(List<label>());

        // Add face to its color group
        r.colorGroups[chosenColor].append(face);

        // Remove from uncolored list
        for (label idx = 0; idx < uncolored.size(); idx++)
        {
            if (uncolored[idx] == face)
            {
                uncolored[idx] = uncolored.last();
                uncolored.remove();  // DynamicList uses remove()()
                break;
            }
        }
    }

    return r;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                            VkBuffer Implementation
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

Foam::VK_BUFFER_CLASS_NAME::VK_BUFFER_CLASS_NAME()
:
    buffer_(VK_NULL_HANDLE),
    memory_(VK_NULL_HANDLE),
    size_(0),
    usage_(0),
    valid_(false),
    mappedPtr_(nullptr)
{}

Foam::VK_BUFFER_CLASS_NAME::~VK_BUFFER_CLASS_NAME()
{
    destroy();
}

void Foam::VK_BUFFER_CLASS_NAME::destroy()
{
    if (buffer_ != VK_NULL_HANDLE)
    {
        vkDestroyBuffer(device_, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
    }
    if (memory_ != VK_NULL_HANDLE)
    {
        vkFreeMemory(device_, memory_, nullptr);
        memory_ = VK_NULL_HANDLE;
    }
    mappedPtr_ = nullptr;
    size_      = 0;
    valid_     = false;
}

bool Foam::VK_BUFFER_CLASS_NAME::create
(
    VkDevice                device,
    const VkPhysicalDeviceMemoryProperties& memProps,
    VkDeviceSize           size,
    VkBufferUsageFlags     usage,
    VkMemoryPropertyFlags  memFlags
)
{
    VkBufferCreateInfo bufInfo = {};
    bufInfo.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size        = size;
    bufInfo.usage       = usage;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device, &bufInfo, nullptr, &buffer_) != VK_SUCCESS)
        return false;

    // Find suitable memory type
    VkMemoryRequirements memReq;
    vkGetBufferMemoryRequirements(device, buffer_, &memReq);

    uint32_t memType = ~0u;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
    {
        if ((memReq.memoryTypeBits & (1u << i)) != 0
            && (memProps.memoryTypes[i].propertyFlags & memFlags) == memFlags)
        {
            memType = i;
            break;
        }
    }

    if (memType == ~0u)
    {
        // Fall back to any compatible type
        for (uint32_t i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((memReq.memoryTypeBits & (1u << i)) != 0)
            {
                memType = i;
                break;
            }
        }
    }

    if (memType == ~0u)
    {
        vkDestroyBuffer(device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo allocInfo = {};
    allocInfo.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReq.size;
    allocInfo.memoryTypeIndex = memType;

    if (vkAllocateMemory(device, &allocInfo, nullptr, &memory_) != VK_SUCCESS)
    {
        vkDestroyBuffer(device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return false;
    }

    if (vkBindBufferMemory(device, buffer_, memory_, 0) != VK_SUCCESS)
    {
        vkFreeMemory(device, memory_, nullptr);
        vkDestroyBuffer(device, buffer_, nullptr);
        memory_ = VK_NULL_HANDLE;
        buffer_ = VK_NULL_HANDLE;
        return false;
    }

    size_   = size;
    usage_  = usage;
    valid_  = true;
    return true;
}

bool Foam::VK_BUFFER_CLASS_NAME::createStaging
(
    VkDevice                       device,
    const VkPhysicalDeviceMemoryProperties& memProps,
    VkDeviceSize                   size
)
{
    // A staging buffer is host-visible (CPU can write/read it)
    return create
    (
        device,
        memProps,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    );
}

bool Foam::VK_BUFFER_CLASS_NAME::upload(const void* data, VkDeviceSize sz, VkDeviceSize offset)
{
    if (!valid_ || !mappedPtr_)
        return false;
    std::memcpy(static_cast<char*>(mappedPtr_) + offset, data, sz);
    return true;
}

bool Foam::VK_BUFFER_CLASS_NAME::download(void* data, VkDeviceSize sz, VkDeviceSize offset)
{
    if (!valid_ || !mappedPtr_)
        return false;
    std::memcpy(data, static_cast<const char*>(mappedPtr_) + offset, sz);
    return true;
}

bool Foam::VK_BUFFER_CLASS_NAME::map(VkDeviceSize offset, VkDeviceSize size)
{
    if (!valid_ || mappedPtr_ != nullptr)
        return false;
    VkDeviceSize mapSize = (size == VK_WHOLE_SIZE) ? size_ : size;
    if (vkMapMemory(device_, memory_, offset, mapSize, 0, &mappedPtr_) != VK_SUCCESS)
        return false;
    return true;
}

void Foam::VK_BUFFER_CLASS_NAME::unmap()
{
    mappedPtr_ = nullptr;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                         VulkanSpMV Implementation
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

// GLSL Compute Shader: CSR SpMV with face coloring (Plan B)
// Each color group is dispatched as a separate workgroup batch.
// Faces within the same color group write to disjoint cells → no atomics needed.

static const char* SPARSE_SPMV_SHADER_PLAN_A = R"(
#version 450
// Plan A: atomic add (simple but has contention overhead)
layout(binding = 0) readonly  buffer ValuesBuf  { float vals[]; };
layout(binding = 1) readonly  buffer ColIdxBuf  { int   cols[]; };
layout(binding = 2) readonly  buffer RowPtrBuf   { int   rowPtr[]; };
layout(binding = 3) readonly  buffer PsiBuf      { float psi[]; };
layout(binding = 4) writeonly buffer ApsiBuf     { float Apsi[]; };
layout(binding = 5) uniform   BufInfo { int nNonZeros; int nCells; };

layout(local_size_x = 256) in;
shared float shared_psi[256];

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= nNonZeros) return;

    uint lid = gl_LocalInvocationIndex;
    uint wgSize = gl_WorkGroupSize.x;
    uint wgId = gl_WorkGroupID.x;
    uint nWG = gl_NumWorkGroups.x;

    // Each workgroup processes a chunk of CSR entries
    // The CSR entries map to: Apsi[owner] += lower * psi[neighbor]
    //                         Apsi[neighbor] += upper * psi[owner]
    // We use atomic float add to handle scatter writes

    float val = vals[gid];
    int   col = cols[gid];
    float x   = psi[col];
    atomicAdd(Apsi[gid / 2], val * x);  // gid/2 maps to cell index (2 entries per face)
}
)";

static const char* SPARSE_SPMV_SHADER_PLAN_B = R"(
#version 450
// Plan B: face coloring — each color group writes to disjoint cells
// Descriptor set layout:
//  b0: values  (float,  CSR non-zero values)
//  b1: colIdx  (int,    CSR column indices)
//  b2: rowPtr  (int,    CSR row pointers)
//  b3: psi     (float,  input vector)
//  b4: Apsi    (float,  output vector)
//  b5: faceToCsrLower (int, face → CSR entry for lower contribution)
//  b6: faceToCsrUpper (int, face → CSR entry for upper contribution)
//  b7: uAddr   (int,    owner cell for each face)
//  b8: lAddr   (int,    neighbor cell for each face)

layout(binding = 0) readonly buffer ValuesBuf       { float vals[]; };
layout(binding = 1) readonly buffer ColIdxBuf       { int   cols[]; };
layout(binding = 2) readonly buffer PsiBuf           { float psi[]; };
layout(binding = 3) writeonly buffer ApsiBuf        { float Apsi[]; };
layout(binding = 4) readonly buffer FaceToCsrLower  { int   f2cLower[]; };
layout(binding = 5) readonly buffer FaceToCsrUpper   { int   f2cUpper[]; };
layout(binding = 6) readonly buffer AddrBuf         { int   addr[]; };  // [uAddr... | lAddr...]
layout(binding = 7) uniform   UniformBuf {
    int nFaces;
    int pad0;
    int pad1;
    int pad2;
};

layout(local_size_x = 256) in;

// diag kernel: Apsi[cell] = diag[cell] * psi[cell]
// Dispatched with nCells threads, separate from face kernel
)";

static const char* DIAG_KERNEL_SHADER = R"(
#version 450
layout(binding = 0) readonly  buffer DiagBuf  { float diag[]; };
layout(binding = 1) readonly  buffer PsiBuf   { float psi[]; };
layout(binding = 2) writeonly buffer ApsiBuf  { float Apsi[]; };
layout(binding = 3) uniform   UniformBuf { int nCells; int pad0; int pad1; int pad2; };

layout(local_size_x = 256) in;

void main() {
    uint cell = gl_GlobalInvocationID.x;
    if (cell >= nCells) return;
    Apsi[cell] = diag[cell] * psi[cell];
}
)";

static const char* SPMV_FACE_SHADER_PLAN_B = R"(
#version 450
// Face SpMV kernel (Plan B: color groups)
// Each color group is dispatched as nFaces_color threads
// All faces within the same color write to disjoint cells → no atomics

layout(binding = 0) readonly buffer ValuesBuf     { float vals[]; };
layout(binding = 1) readonly buffer ColIdxBuf     { int   cols[]; };
layout(binding = 2) readonly buffer PsiBuf         { float psi[]; };
layout(binding = 3) writeonly buffer ApsiBuf      { float Apsi[]; };
layout(binding = 4) readonly buffer FaceToCsrLower { int   f2cLower[]; };
layout(binding = 5) readonly buffer FaceToCsrUpper { int   f2cUpper[]; };
layout(binding = 6) readonly buffer AddrBuf        { int   addr[]; };   // owner(nFaces) + neighbor(nFaces)
layout(binding = 7) uniform   FaceUniform {
    int nFaces;
    int pad0;
    int pad1;
    int pad2;
};

layout(local_size_x = 256) in;

void main() {
    uint face = gl_GlobalInvocationID.x;
    if (face >= nFaces) return;

    // Lower contribution: Apsi[owner] += lower[face] * psi[neighbor]
    int csrIdxLower = f2cLower[face];
    int ownerCell   = addr[face];              // first half of addr[]
    int neighCell   = addr[nFaces + face];      // second half of addr[]
    float lowerVal  = vals[csrIdxLower];
    float psiNeigh  = psi[neighCell];
    Apsi[ownerCell] += lowerVal * psiNeigh;

    // Upper contribution: Apsi[neighbor] += upper[face] * psi[owner]
    int csrIdxUpper = f2cUpper[face];
    float upperVal  = vals[csrIdxUpper];
    float psiOwner  = psi[ownerCell];
    Apsi[neighCell] += upperVal * psiOwner;
}
)";


Foam::VulkanSpMV::VulkanSpMV
(
    const VulkanComputeContext& ctx,
    const Config& cfg
)
:
    ctx_(ctx),
    config_(cfg),
    spmvPlanBModule_(VK_NULL_HANDLE),
    diagKernelModule_(VK_NULL_HANDLE),
    dsl_(VK_NULL_HANDLE),
    dp_(VK_NULL_HANDLE),
    ds_(VK_NULL_HANDLE),
    initialized_(false),
    useExternalTopology_(false),
    extOwnerBuf_(),      // Use default constructor
    extNeighborBuf_(),   // Use default constructor
    extFaceIdxBuf_()     // Use default constructor
{}

Foam::VulkanSpMV::~VulkanSpMV()
{
    destroy();
}

void Foam::VulkanSpMV::destroy()
{
    VkDevice dev = ctx_.device();
    if (dev == VK_NULL_HANDLE) return;

    vkDeviceWaitIdle(dev);

    if (pipeline_ != VK_NULL_HANDLE)
        vkDestroyPipeline(dev, pipeline_, nullptr);
    if (pipelineLayout_ != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(dev, pipelineLayout_, nullptr);
    if (ds_ != VK_NULL_HANDLE)
        vkFreeDescriptorSets(dev, dp_, 1, &ds_);
    if (dsl_ != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(dev, dsl_, nullptr);
    if (dp_ != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(dev, dp_, nullptr);

    bufValues_.destroy();
    bufPsi_.destroy();
    bufApsi_.destroy();

    // Only destroy topology buffers if we own them
    if (!useExternalTopology_)
    {
        bufOwner_.destroy();
        bufNeighbor_.destroy();
        bufFaceIdx_.destroy();
    }

    for (label i = 0; i < stageFaceIdx_.size(); i++)
        stageFaceIdx_[i].destroy();
    stageValues_.destroy();
    stagePsi_.destroy();
    stageApsi_.destroy();
    stageOwner_.destroy();
    stageNeighbor_.destroy();

    if (spmvPlanBModule_ != VK_NULL_HANDLE)
        vkDestroyShaderModule(dev, spmvPlanBModule_, nullptr);
    if (diagKernelModule_ != VK_NULL_HANDLE)
        vkDestroyShaderModule(dev, diagKernelModule_, nullptr);

    initialized_ = false;
}

bool Foam::VulkanSpMV::loadSpv(const char* filePath, VkShaderModule* outModule)
{
    // Read SPIR-V binary from disk
    FILE* fp = fopen(filePath, "rb");
    if (!fp)
    {
        Info << "[VulkanSpMV] Cannot open SPIR-V file: " << filePath << endl;
        return false;
    }

    // Get file size
    fseek(fp, 0, SEEK_END);
    long fileSize = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    if (fileSize <= 0 || fileSize % 4 != 0)
    {
        Info << "[VulkanSpMV] Invalid SPIR-V file size: " << fileSize << endl;
        fclose(fp);
        return false;
    }

    // Read SPIR-V words (32-bit)
    std::vector<uint32_t> spvCode(fileSize / 4);
    size_t readCount = fread(spvCode.data(), 4, spvCode.size(), fp);
    fclose(fp);

    if (readCount != spvCode.size())
    {
        Info << "[VulkanSpMV] Failed to read SPIR-V file" << endl;
        return false;
    }

    // Create shader module
    VkShaderModuleCreateInfo createInfo = {};
    createInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = fileSize;
    createInfo.pCode    = spvCode.data();

    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx_.device(), &createInfo, nullptr, &module) != VK_SUCCESS)
    {
        Info << "[VulkanSpMV] Failed to create shader module from: " << filePath << endl;
        return false;
    }

    *outModule = module;
    if (config_.verbose)
        Info << "[VulkanSpMV] Loaded SPIR-V: " << filePath << " (" << fileSize << " bytes)" << endl;
    return true;
}

bool Foam::VulkanSpMV::createDescriptorSet()
{
    // Descriptor set layout for Plan B shader:
    // b0: values  (storage buffer, read-only, face-order: lower/upper pairs)
    // b1: psi     (storage buffer, read-only)
    // b2: Apsi    (storage buffer, write-only)
    // b3: owner   (storage buffer, read-only, owner cell per face)
    // b4: neighbor (storage buffer, read-only, neighbor cell per face)
    // b5: faceIdx (storage buffer, read-only, faces in current color group)
    // b6: uniform  (uniform buffer, nFacesThisColor + nCells)

    VkDescriptorSetLayoutBinding bindings[] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 6, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    };

    VkDescriptorSetLayoutCreateInfo dslInfo = {};
    dslInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslInfo.bindingCount = 7;
    dslInfo.pBindings    = bindings;

    if (vkCreateDescriptorSetLayout(ctx_.device(), &dslInfo, nullptr, &dsl_) != VK_SUCCESS)
        return false;

    // Descriptor pool: enough for 2 sets, 7 storage + 1 uniform each
    VkDescriptorPoolSize poolSizes[2] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14 },  // 7 per set * 2 sets
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,  2 },  // 1 per set * 2 sets
    };
    VkDescriptorPoolCreateInfo dpInfo = {};
    dpInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpInfo.maxSets       = 2;
    dpInfo.poolSizeCount = 2;
    dpInfo.pPoolSizes    = poolSizes;

    if (vkCreateDescriptorPool(ctx_.device(), &dpInfo, nullptr, &dp_) != VK_SUCCESS)
    {
        vkDestroyDescriptorSetLayout(ctx_.device(), dsl_, nullptr);
        dsl_ = VK_NULL_HANDLE;
        return false;
    }

    VkDescriptorSetAllocateInfo dsAlloc = {};
    dsAlloc.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsAlloc.descriptorPool     = dp_;
    dsAlloc.descriptorSetCount = 1;
    dsAlloc.pSetLayouts        = &dsl_;

    if (vkAllocateDescriptorSets(ctx_.device(), &dsAlloc, &ds_) != VK_SUCCESS)
    {
        vkDestroyDescriptorPool(ctx_.device(), dp_, nullptr);
        dp_ = VK_NULL_HANDLE;
        vkDestroyDescriptorSetLayout(ctx_.device(), dsl_, nullptr);
        dsl_ = VK_NULL_HANDLE;
        return false;
    }

    return true;
}

bool Foam::VulkanSpMV::createPipeline()
{
    // Load SPIR-V shader for Plan B (face coloring, zero atomic)
    const char* spvPath = config_.spvPath;
    if (!spvPath || strlen(spvPath) == 0)
    {
        spvPath = "spmv_planB.spv";
    }

    if (!loadSpv(spvPath, &spmvPlanBModule_))
    {
        Info << "[VulkanSpMV] Failed to load SPIR-V: " << spvPath << endl;
        Info << "  Compile with: glslc --target-env=vulkan1.0 spmv_planB.comp -o spmv_planB.spv" << endl;
        return false;
    }

    // Shader stage
    VkPipelineShaderStageCreateInfo stageInfo = {};
    stageInfo.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stageInfo.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = spmvPlanBModule_;
    stageInfo.pName  = "main";

    // Pipeline layout
    VkPipelineLayoutCreateInfo pipelineLayoutInfo = {};
    pipelineLayoutInfo.sType          = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts    = &dsl_;
    pipelineLayoutInfo.pushConstantRangeCount = 0;

    if (vkCreatePipelineLayout(ctx_.device(), &pipelineLayoutInfo, nullptr, &pipelineLayout_)
        != VK_SUCCESS)
    {
        Info << "[VulkanSpMV] Failed to create pipeline layout" << endl;
        return false;
    }

    // Compute pipeline
    VkComputePipelineCreateInfo pipelineInfo = {};
    pipelineInfo.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage   = stageInfo;
    pipelineInfo.layout  = pipelineLayout_;
    pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
    pipelineInfo.basePipelineIndex = -1;

    if (vkCreateComputePipelines(ctx_.device(), VK_NULL_HANDLE, 1,
        &pipelineInfo, nullptr, &pipeline_) != VK_SUCCESS)
    {
        Info << "[VulkanSpMV] Failed to create compute pipeline" << endl;
        return false;
    }

    if (config_.verbose)
        Info << "[VulkanSpMV] Pipeline created from: " << spvPath << endl;

    return true;
}


bool Foam::VulkanSpMV::uploadCsrData
(
    const LduToCsrConverter<scalar,scalar,scalar>::CsrMatrix& csr,
    const LduToCsrConverter<scalar,scalar,scalar>::CsrAddressing& addr
)
{
    // For Plan B: upload data in face-order layout
    //   values[2*face+0] = lower[face]
    //   values[2*face+1] = upper[face]
    //   owner[face] = owner cell
    //   neighbor[face] = neighbor cell

    label nFaces = addr.ownerCell.size();
    label nCells = csr.nCells;

    // --- Build face-order values array ---
    List<scalar> faceValues(2 * nFaces);
    for (label face = 0; face < nFaces; face++)
    {
        // Use CsrAddressing to map face -> CSR entry indices
        // (Need to add faceToCsrLower/faceToCsrUpper to CsrAddressing)
        // For now, assume they exist:
        label idxL = addr.faceToCsrLower[face];
        label idxU = addr.faceToCsrUpper[face];
        faceValues[2 * face]     = csr.values[idxL];
        faceValues[2 * face + 1] = csr.values[idxU];
    }

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    if (cmd == VK_NULL_HANDLE) return false;

    // Upload face-order values
    if (!stageValues_.upload(faceValues.data(),
            (2 * nFaces) * sizeof(scalar)))
        return false;
    VkBufferCopy copy = {0, 0, (2 * nFaces) * sizeof(scalar)};
    vkCmdCopyBuffer(cmd, stageValues_.handle(), bufValues_.handle(), 1, &copy);

    // Upload owner array
    if (!stageOwner_.upload(addr.ownerCell.begin(),
            nFaces * sizeof(label)))
        return false;
    copy.size = nFaces * sizeof(label);
    vkCmdCopyBuffer(cmd, stageOwner_.handle(), bufOwner_.handle(), 1, &copy);

    // Upload neighbor array
    if (!stageNeighbor_.upload(addr.neighborCell.begin(),
            nFaces * sizeof(label)))
        return false;
    copy.size = nFaces * sizeof(label);
    vkCmdCopyBuffer(cmd, stageNeighbor_.handle(), bufNeighbor_.handle(), 1, &copy);

    // Submit and wait (static data: values, owner, neighbor)
    vkEndCommandBuffer(cmd);
    VkSubmitInfo submitInfo = {};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    vkQueueSubmit(ctx_.queue(), 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.queue());
    vkFreeCommandBuffers(ctx_.device(), ctx_.cmdPool(), 1, &cmd);

    // Upload per-color face index arrays to staging buffers
    // (Each staging buffer is host-visible; data is uploaded via upload(),
    //  and will be copied to bufFaceIdx_ per dispatch in multiplySync)
    for (label c = 0; c < addr.colorGroups.size(); c++)
    {
        const List<label>& group = addr.colorGroups[c];
        label sz = group.size();
        if (sz > 0)
        {
            if (!stageFaceIdx_[c].upload(group.cdata(), sz * sizeof(label)))
                return false;
        }
    }

    return true;
}

bool Foam::VulkanSpMV::initialize
(
    const LduToCsrConverter<scalar,scalar,scalar>::CsrMatrix& csr,
    const LduToCsrConverter<scalar,scalar,scalar>::CsrAddressing& addr
)
{
    if (!createDescriptorSet())
    {
        Info << "[VulkanSpMV] createDescriptorSet failed" << endl;
        return false;
    }

    if (!createBuffers(csr, addr))
    {
        Info << "[VulkanSpMV] createBuffers failed" << endl;
        return false;
    }

    if (!uploadCsrData(csr, addr))
    {
        Info << "[VulkanSpMV] uploadCsrData failed" << endl;
        return false;
    }

    // Store face coloring data for multiplySync dispatch loop
    colorGroups_ = addr.colorGroups;
    nColors_     = addr.nColors;

    // Update descriptor set with buffer handles (Plan B layout)
    // binding 0: values (face-order)
    // binding 1: psi
    // binding 2: Apsi
    // binding 3: owner
    // binding 4: neighbor
    // binding 5: faceIdx (updated per color dispatch)
    // binding 6: uniform (nFacesThisColor, nCells)

    VkDescriptorBufferInfo bufInfo0 = {bufValues_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo1 = {bufPsi_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo2 = {bufApsi_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo3 = {bufOwner_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo4 = {bufNeighbor_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo5 = {bufFaceIdx_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo6 = {uboBuf_.handle(), 0, 8};

    VkWriteDescriptorSet writes[] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo0, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo1, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo2, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 3, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo3, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 4, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo4, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 5, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo5, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 6, 0, 1,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufInfo6, nullptr},
    };
    vkUpdateDescriptorSets(ctx_.device(), 7, writes, 0, nullptr);

    initialized_ = true;
    if (config_.verbose)
        Info << "[VulkanSpMV] Initialized: " << csr.nCells << " cells, "
             << csr.nNonZeros << " non-zeros, " << addr.nColors << " face colors" << endl;
    return true;
}

bool Foam::VulkanSpMV::initializeExternalTopology
(
    const LduToCsrConverter<scalar,scalar,scalar>::CsrMatrix& csr,
    const LduToCsrConverter<scalar,scalar,scalar>::CsrAddressing& addr,
    VkBuffer_T* externalOwner,
    VkBuffer_T* externalNeighbor,
    const List<List<label>>& colorGroups,
    label nColors,
    VkBuffer_T* externalFaceIdx,
    label maxColorGroupSize
)
{
    // Store shared topology references
    colorGroups_ = colorGroups;
    nColors_     = nColors;

    VkPhysicalDeviceMemoryProperties memProps = ctx_.memProps();
    label nFaces = addr.ownerCell.size();
    label nCells = csr.nCells;

    // Create descriptor set and pipeline (same as normal initialize)
    if (!createDescriptorSet())
    {
        Info << "[VulkanSpMV] initializeExternalTopology: createDescriptorSet failed" << endl;
        return false;
    }

    // Create only SpMV-specific buffers (values, psi, Apsi, ubo)
    // Skip owner/neighbor/faceIdx — use external handles
    {
        if (!bufValues_.create(ctx_.device(), memProps,
                (2 * nFaces) * sizeof(scalar),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return false;

        if (!bufPsi_.create(ctx_.device(), memProps,
                nCells * sizeof(scalar),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return false;

        if (!bufApsi_.create(ctx_.device(), memProps,
                nCells * sizeof(scalar),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return false;

        if (!uboBuf_.create(ctx_.device(), memProps,
                8,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return false;
    }

    // Create staging buffers (only for values, psi, Apsi)
    {
        if (!stageValues_.createStaging(ctx_.device(), memProps,
                (2 * nFaces) * sizeof(scalar)))
            return false;
        if (!stagePsi_.createStaging(ctx_.device(), memProps,
                nCells * sizeof(scalar)))
            return false;
        if (!stageApsi_.createStaging(ctx_.device(), memProps,
                nCells * sizeof(scalar)))
            return false;
    }

    // Store external buffer handles (DO NOT own — caller manages lifetime)
    useExternalTopology_ = true;
    extOwnerBuf_.setHandle(externalOwner);
    extNeighborBuf_.setHandle(externalNeighbor);
    extFaceIdxBuf_.setHandle(externalFaceIdx);

    // Upload face-order values (same as normal initialize)
    List<scalar> faceValues(2 * nFaces);
    for (label face = 0; face < nFaces; face++)
    {
        label idxL = addr.faceToCsrLower[face];
        label idxU = addr.faceToCsrUpper[face];
        faceValues[2 * face]     = csr.values[idxL];
        faceValues[2 * face + 1] = csr.values[idxU];
    }

    {
        if (!stageValues_.upload(faceValues.data(),
                (2 * nFaces) * sizeof(scalar)))
            return false;

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        VkBufferCopy copy = {0, 0, (2 * nFaces) * sizeof(scalar)};
        vkCmdCopyBuffer(cmd, stageValues_.handle(), bufValues_.handle(), 1, &copy);
        ctx_.submitCommandBuffer(cmd);
    }

    // Update descriptor set with buffer handles
    // binding 3,4,5 use external topology buffers
    VkDescriptorBufferInfo bufInfo0 = {bufValues_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo1 = {bufPsi_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo2 = {bufApsi_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo3 = {extOwnerBuf_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo4 = {extNeighborBuf_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo5 = {extFaceIdxBuf_.handle(), 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bufInfo6 = {uboBuf_.handle(), 0, 8};

    VkWriteDescriptorSet writes[] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo0, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo1, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo2, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 3, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo3, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 4, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo4, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 5, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo5, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_, 6, 0, 1,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufInfo6, nullptr},
    };
    vkUpdateDescriptorSets(ctx_.device(), 7, writes, 0, nullptr);

    initialized_ = true;
    if (config_.verbose)
        Info << "[VulkanSpMV] Initialized with external topology: "
             << csr.nCells << " cells, " << csr.nNonZeros << " non-zeros, "
             << nColors << " face colors" << endl;
    return true;
}

bool Foam::VulkanSpMV::uploadPsi(const float* psi, label nCells)
{
    if (!stagePsi_.upload(psi, nCells * sizeof(float)))
        return false;

    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    if (cmd == VK_NULL_HANDLE) return false;

    VkBufferCopy copy = {0, 0, nCells * sizeof(float)};
    vkCmdCopyBuffer(cmd, stagePsi_.handle(), bufPsi_.handle(), 1, &copy);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo = {};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    vkQueueSubmit(ctx_.queue(), 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.queue());
    vkFreeCommandBuffers(ctx_.device(), ctx_.cmdPool(), 1, &cmd);

    return true;
}

bool Foam::VulkanSpMV::multiply(const scalar* psi, scalar* Apsi, label nCells)
{
    // Non-blocking version: delegates to multiplySync (blocking) for now.
    // TODO: implement async dispatch with fence-based synchronization.
    return multiplySync(psi, Apsi, nCells);
}

bool Foam::VulkanSpMV::clearApsi(label nCells)
{
    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    if (cmd == VK_NULL_HANDLE) return false;

    vkCmdFillBuffer(cmd, bufApsi_.handle(), 0,
        nCells * sizeof(scalar), 0);

    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo = {};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    vkQueueSubmit(ctx_.queue(), 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.queue());
    vkFreeCommandBuffers(ctx_.device(), ctx_.cmdPool(), 1, &cmd);

    return true;
}

bool Foam::VulkanSpMV::downloadApsi(scalar* Apsi, label nCells)
{
    VkCommandBuffer cmd = ctx_.createCommandBuffer();
    if (cmd == VK_NULL_HANDLE) return false;

    VkBufferCopy copy = {0, 0, nCells * sizeof(scalar)};
    vkCmdCopyBuffer(cmd, bufApsi_.handle(), stageApsi_.handle(), 1, &copy);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo submitInfo = {};
    submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers    = &cmd;
    vkQueueSubmit(ctx_.queue(), 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx_.queue());

    if (!stageApsi_.download(Apsi, nCells * sizeof(scalar)))
    {
        vkFreeCommandBuffers(ctx_.device(), ctx_.cmdPool(), 1, &cmd);
        return false;
    }

    vkFreeCommandBuffers(ctx_.device(), ctx_.cmdPool(), 1, &cmd);
    return true;
}

bool Foam::VulkanSpMV::multiplySync(const scalar* psi, scalar* Apsi, label nCells)
{
    if (!initialized_)
    {
        Info << "[VulkanSpMV] Not initialized" << endl;
        return false;
    }

    // Step 1: Upload psi to GPU (convert double to float)
    std::vector<float> psiFloat(nCells);
    for (label i = 0; i < nCells; i++)
        psiFloat[i] = static_cast<float>(psi[i]);
    if (!uploadPsi(psiFloat.data(), nCells))
    {
        Info << "[VulkanSpMV] uploadPsi failed" << endl;
        return false;
    }

    // Step 2: Zero Apsi buffer on GPU
    if (!clearApsi(nCells))
    {
        Info << "[VulkanSpMV] clearApsi failed" << endl;
        return false;
    }

    // Step 3: Dispatch compute shader for each color group
    for (label c = 0; c < nColors_; c++)
    {
        const List<label>& faces = colorGroups_[c];
        label nFacesThisColor = faces.size();
        if (nFacesThisColor == 0) continue;

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        if (cmd == VK_NULL_HANDLE)
        {
            Info << "[VulkanSpMV] Failed to create command buffer for color "
                 << c << endl;
            return false;
        }

        // Copy face indices for this color to bufFaceIdx_
        VkBufferCopy copyFace = {0, 0,
            static_cast<VkDeviceSize>(nFacesThisColor * sizeof(label))};
        vkCmdCopyBuffer(cmd, stageFaceIdx_[c].handle(),
            bufFaceIdx_.handle(), 1, &copyFace);

        // Update uniform buffer (binding 6): nFacesThisColor + nCells
        // vkCmdUpdateBuffer writes 8 bytes from CPU data into the GPU buffer
        uint32_t uboData[2] = {
            static_cast<uint32_t>(nFacesThisColor),
            static_cast<uint32_t>(nCells)
        };
        vkCmdUpdateBuffer(cmd, uboBuf_.handle(), 0, 8, uboData);

        // Memory barrier: ensure transfer writes are visible to compute shader
        VkMemoryBarrier memBarrier = {};
        memBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT
                                 | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &memBarrier, 0, nullptr, 0, nullptr);

        // Bind pipeline and descriptor set
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout_, 0, 1, &ds_, 0, nullptr);

        // Dispatch: one workgroup per localSizeX faces
        uint32_t nGroups = static_cast<uint32_t>(
            (nFacesThisColor + config_.localSizeX - 1) / config_.localSizeX);
        vkCmdDispatch(cmd, nGroups, 1, 1);

        vkEndCommandBuffer(cmd);

        VkSubmitInfo submitInfo = {};
        submitInfo.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers    = &cmd;
        vkQueueSubmit(ctx_.queue(), 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx_.queue());
        vkFreeCommandBuffers(ctx_.device(), ctx_.cmdPool(), 1, &cmd);
    }

    // Step 4: Download result
    return downloadApsi(Apsi, nCells);
}


bool Foam::VulkanSpMV::dispatchMultiply(label nCells)
{
    // Dispatch SpMV kernel over all color groups
    // Prerequisites: bufPsi_ uploaded, bufApsi_ cleared
    // Extracted from multiplySync() for reuse by multiplyGpuDirect()

    if (!initialized_) return false;
    if (nColors_ == 0) return true;

    for (label c = 0; c < nColors_; c++)
    {
        const List<label>& faces = colorGroups_[c];
        label nFacesThisColor = faces.size();
        if (nFacesThisColor == 0) continue;

        VkCommandBuffer cmd = ctx_.createCommandBuffer();
        if (cmd == VK_NULL_HANDLE) return false;

        // Copy face indices for this color to bufFaceIdx_
        VkBufferCopy copyFace = {0, 0,
            static_cast<VkDeviceSize>(nFacesThisColor * sizeof(label))};
        vkCmdCopyBuffer(cmd, stageFaceIdx_[c].handle(),
            bufFaceIdx_.handle(), 1, &copyFace);

        // Update uniform buffer (binding 6): nFacesThisColor + nCells
        uint32_t uboData[2] = {
            static_cast<uint32_t>(nFacesThisColor),
            static_cast<uint32_t>(nCells)
        };
        vkCmdUpdateBuffer(cmd, uboBuf_.handle(), 0, 8, uboData);

        // Memory barrier: ensure transfer writes are visible to compute shader
        VkMemoryBarrier memBarrier = {};
        memBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT
                                 | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &memBarrier, 0, nullptr, 0, nullptr);

        // Bind pipeline and descriptor set
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout_, 0, 1, &ds_, 0, nullptr);

        // Dispatch: one workgroup per localSizeX faces
        uint32_t nGroups = static_cast<uint32_t>(
            (nFacesThisColor + config_.localSizeX - 1) / config_.localSizeX);
        vkCmdDispatch(cmd, nGroups, 1, 1);

        ctx_.submitCommandBuffer(cmd);
    }

    return true;
}


bool Foam::VulkanSpMV::multiplyGpuDirect(label nCells)
{
    if (!initialized_)
    {
        Info << "[VulkanSpMV] multiplyGpuDirect: not initialized" << endl;
        return false;
    }

    // Prerequisites: bufPsi_ must be uploaded by caller,
    // bufApsi_ must be cleared by caller (e.g. clearApsi)
    return dispatchMultiply(nCells);
}


bool Foam::VulkanSpMV::multiplyInto
(
    VkCommandBuffer cmd,
    label nCells,
    bool clearBefore
)
{
    if (!initialized_) return false;
    if (nColors_ == 0) return true;

    // Step 1: Optionally clear Apsi buffer
    if (clearBefore)
    {
        vkCmdFillBuffer(cmd, bufApsi_.handle(), 0,
            nCells * sizeof(scalar), 0);

        VkMemoryBarrier clearBarrier = {};
        clearBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        clearBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        clearBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT
                                   | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &clearBarrier, 0, nullptr, 0, nullptr);
    }

    // Step 2: Dispatch each color group with barriers between them
    for (label c = 0; c < nColors_; c++)
    {
        const List<label>& faces = colorGroups_[c];
        label nFacesThisColor = faces.size();
        if (nFacesThisColor == 0) continue;

        // Copy face indices for this color to bufFaceIdx_
        VkBufferCopy copyFace = {0, 0,
            static_cast<VkDeviceSize>(nFacesThisColor * sizeof(label))};
        vkCmdCopyBuffer(cmd, stageFaceIdx_[c].handle(),
            bufFaceIdx_.handle(), 1, &copyFace);

        // Update uniform buffer (binding 6): nFacesThisColor + nCells
        uint32_t uboData[2] = {
            static_cast<uint32_t>(nFacesThisColor),
            static_cast<uint32_t>(nCells)
        };
        vkCmdUpdateBuffer(cmd, uboBuf_.handle(), 0, 8, uboData);

        // Memory barrier: transfer writes → compute reads
        VkMemoryBarrier transferBarrier = {};
        transferBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        transferBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        transferBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT
                                      | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &transferBarrier, 0, nullptr, 0, nullptr);

        // Bind pipeline and dispatch
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
            pipelineLayout_, 0, 1, &ds_, 0, nullptr);

        uint32_t nGroups = static_cast<uint32_t>(
            (nFacesThisColor + config_.localSizeX - 1) / config_.localSizeX);
        vkCmdDispatch(cmd, nGroups, 1, 1);

        // Compute-to-compute barrier between color groups
        // (always needed to make Apsi writes visible to subsequent operations)
        VkMemoryBarrier colorBarrier = {};
        colorBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        colorBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        colorBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT
                                   | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &colorBarrier, 0, nullptr, 0, nullptr);
    }

    return true;
}


void Foam::VulkanSpMV::printInfo() const
{
    if (!initialized_)
    {
        Info << "[VulkanSpMV] Not initialized" << endl;
        return;
    }
    Info << "[VulkanSpMV] Plan: "
         << (config_.useAtomicAdd ? "A (atomic add)" : "B (face coloring)")
         << ", localSize=" << config_.localSizeX << endl;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
//                    Explicit template instantiation
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

// Force instantiation of scalar version (most common for pressure/density fields)


// ************************************************************************* //
