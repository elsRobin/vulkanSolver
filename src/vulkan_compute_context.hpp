/*---------------------------------------------------------------------------*\
  VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  VulkanComputeContext — Vulkan Device/Queue/CommandPool/DescriptorPool

  Standalone header with no external dependencies.
  Only depends on the Vulkan SDK headers.

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanComputeContext_H
#define Foam_VulkanComputeContext_H

#include <vulkan/vulkan.h>
#include <cstdint>

namespace Foam
{

/*---------------------------------------------------------------------------*\
                Class VulkanComputeContext Declaration
\*---------------------------------------------------------------------------*/

class VulkanComputeContext
{
    // Private Data
    VkInstance         instance_;
    VkPhysicalDevice   physicalDevice_;
    VkDevice           device_;
    VkQueue            computeQueue_;
    uint32_t           queueFamilyIndex_;
    VkCommandPool      commandPool_;
    VkDescriptorPool   descriptorPool_;
    bool               initialized_;
    mutable VkPhysicalDeviceMemoryProperties memProps_;

public:

    // Constructors
    VulkanComputeContext();
    ~VulkanComputeContext();

    // No copy
    VulkanComputeContext(const VulkanComputeContext&) = delete;
    VulkanComputeContext& operator=(const VulkanComputeContext&) = delete;

    // Two-phase initialization (construction + init)
    bool init();
    void destroy();

    bool isValid() const { return initialized_; }

    // Device access
    VkDevice        device()   const { return device_; }
    VkQueue         queue()    const { return computeQueue_; }
    VkCommandPool   cmdPool()  const { return commandPool_; }
    VkDescriptorPool descPool() const { return descriptorPool_; }
    uint32_t        qfi()      const { return queueFamilyIndex_; }

    // Physical device queries
    VkPhysicalDeviceMemoryProperties memProps() const;
    VkPhysicalDeviceProperties      devProps()  const;

    // Command buffer helpers
    VkCommandBuffer createCommandBuffer() const;
    void submitCommandBuffer(VkCommandBuffer cmd, bool wait = true) const;

    // Static helpers
    static bool isComputeCapable(uint32_t qfi, const VkQueueFamilyProperties& props);

    // Diagnostics
    void printInfo() const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

#endif

// ************************************************************************* //
