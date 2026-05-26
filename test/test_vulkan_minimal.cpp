/*---------------------------------------------------------------------------*\
  Minimal Vulkan Test - Just Initialize and Check Device
\*---------------------------------------------------------------------------*/

#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>

#ifdef _WIN32
    #define VK_USE_PLATFORM_WIN32_KHR
#endif

int main() {
    std::cout << "=== Minimal Vulkan Test ===" << std::endl;

    // Create instance
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo instInfo{};
    instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instInfo.pApplicationInfo = &appInfo;

    VkInstance instance;
    VkResult res = vkCreateInstance(&instInfo, nullptr, &instance);
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to create instance: " << res << std::endl;
        return 1;
    }
    std::cout << "[OK] Instance created" << std::endl;

    // Get physical device
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (count == 0) {
        std::cerr << "No devices" << std::endl;
        return 1;
    }

    std::vector<VkPhysicalDevice> devs(count);
    vkEnumeratePhysicalDevices(instance, &count, devs.data());

    VkPhysicalDevice gpu = devs[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    std::cout << "[OK] Device: " << props.deviceName << std::endl;

    // Check features
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(gpu, &features);
    std::cout << "[OK] Device features queried" << std::endl;
    // Compute shader support is implied by compute queue family existence

    // Find compute queue
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qfps(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qcount, qfps.data());

    uint32_t qfi = 0;
    for (uint32_t i = 0; i < qcount; i++) {
        if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfi = i;
            std::cout << "[OK] Compute queue: family " << i << ", " << qfps[i].queueCount << " queues" << std::endl;
            break;
        }
    }

    // Create device
    float pri = 1.0f;
    VkDeviceQueueCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex = qfi;
    qi.queueCount = 1;
    qi.pQueuePriorities = &pri;

    VkDeviceCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;

    VkDevice device;
    res = vkCreateDevice(gpu, &di, nullptr, &device);
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to create device: " << res << std::endl;
        return 1;
    }
    std::cout << "[OK] Device created" << std::endl;

    // Get queue
    VkQueue queue;
    vkGetDeviceQueue(device, qfi, 0, &queue);
    std::cout << "[OK] Queue obtained" << std::endl;

    // Create command pool
    VkCommandPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.queueFamilyIndex = qfi;

    VkCommandPool cmdPool;
    res = vkCreateCommandPool(device, &ci, nullptr, &cmdPool);
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to create command pool: " << res << std::endl;
        return 1;
    }
    std::cout << "[OK] Command pool created" << std::endl;

    // Allocate command buffer
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = cmdPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd;
    res = vkAllocateCommandBuffers(device, &ai, &cmd);
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to allocate command buffer: " << res << std::endl;
        return 1;
    }
    std::cout << "[OK] Command buffer allocated" << std::endl;

    // Begin command buffer
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    res = vkBeginCommandBuffer(cmd, &bi);
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to begin command buffer: " << res << std::endl;
        return 1;
    }
    std::cout << "[OK] Command buffer begun" << std::endl;

    // End command buffer
    vkEndCommandBuffer(cmd);
    std::cout << "[OK] Command buffer ended" << std::endl;

    // Submit
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    res = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    if (res != VK_SUCCESS) {
        std::cerr << "Failed to submit: " << res << std::endl;
        return 1;
    }
    std::cout << "[OK] Queue submitted" << std::endl;

    // Wait
    vkQueueWaitIdle(queue);
    std::cout << "[OK] Queue idle" << std::endl;

    // Cleanup
    vkFreeCommandBuffers(device, cmdPool, 1, &cmd);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    std::cout << "\n=== All Tests Passed ===" << std::endl;
    return 0;
}
