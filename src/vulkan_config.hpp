/*---------------------------------------------------------------------------*\
    VulkanSolver: GPU-Accelerated Sparse Linear Solvers
-------------------------------------------------------------------------------
  vulkanConfig.H — Runtime Configuration for VulkanPCG

  Provides centralized configuration management with support for:
  - Environment variables
  - Configuration files
  - Runtime queries

  Windows-specific paths and settings are handled transparently.

\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanConfig_H
#define Foam_VulkanConfig_H

// VULKAN_STANDALONE: use type stubs
    #include "vulkan_standalone.hpp"

#include <string>
#include <map>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                         Class VulkanConfig Declaration
\*---------------------------------------------------------------------------*/

class VulkanConfig
{
    // Private data

        //- Configuration values
        mutable std::map<std::string, std::string> values_;

        //- Configuration file path
        fileName configFile_;

        //- Whether configuration has been loaded
        mutable bool loaded_;

    // Private Member Functions

        //- Load configuration from file
        void loadFromFile() const;

        //- Load configuration from environment variables
        void loadFromEnvironment() const;

        //- Get environment variable (cross-platform)
        static std::string getEnv(const char* name);

        //- Check if environment variable exists
        static bool hasEnv(const char* name);

public:

    // Static instance for singleton pattern
    static const VulkanConfig& instance();

    // Constructors

        //- Default constructor
        VulkanConfig();

    // Member Functions

        //- Get string value with default
        std::string getString
        (
            const std::string& key,
            const std::string& defaultVal = ""
        ) const;

        //- Get integer value with default
        int getInt(const std::string& key, int defaultVal = 0) const;

        //- Get float value with default
        float getFloat(const std::string& key, float defaultVal = 0.0f) const;

        //- Get boolean value with default
        bool getBool(const std::string& key, bool defaultVal = false) const;

        //- Check if key exists
        bool hasKey(const std::string& key) const;

        //- Set value (for programmatic configuration)
        void set(const std::string& key, const std::string& value);

        //- Reload configuration
        void reload() const;

        //- Print configuration to output
        void print(Ostream& os) const;

    // Convenience accessors for common settings

        //- Verbose logging enabled?
        bool verbose() const
        {
            return getBool("VULKAN_VERBOSE", false);
        }

        //- Phase 5 GPU assembly enabled?
        bool phase5Enabled() const
        {
            return getBool("VULKAN_PHASE5", false);
        }

        //- Force GPU (disable CPU fallback)?
        bool forceGPU() const
        {
            return getBool("VULKAN_FORCE_GPU", false);
        }

        //- Shader search path
        std::string shaderPath() const
        {
            return getString("VULKAN_SHADER_PATH", "");
        }

        //- Maximum GPU memory to use (MB)
        int maxGPUMemoryMB() const
        {
            return getInt("VULKAN_MAX_GPU_MEMORY_MB", 0);  // 0 = unlimited
        }

        //- Preferred GPU device index
        int preferredGPU() const
        {
            return getInt("VULKAN_PREFERRED_GPU", 0);
        }

        //- Disable Vulkan?
        bool disabled() const
        {
            return hasEnv("VKS_DISABLE_VULKAN");
        }

        //- Get SPIR-V shader file path (searches in configured paths)
        fileName resolveShaderPath(const word& shaderName) const;
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
