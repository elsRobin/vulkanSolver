/*---------------------------------------------------------------------------*\
  vulkanConfig.C — Runtime Configuration Implementation

  CRITICAL: Windows headers must be included BEFORE any standard library headers
  to avoid macro conflicts (e.g., DebugInfo macro in messageStream.H
  conflicts with Windows SDK field names in winnt.h).

\*---------------------------------------------------------------------------*/

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    // CRITICAL: Define WIN32_LEAN_AND_MEAN to exclude winerror.h BEFORE including windows.h
    // This prevents Windows SDK error macros (ERROR_IGNORE, etc.) from conflicting
    // with the error handling module enum members (IGNORE, etc.)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>

    // CRITICAL (2026-05-14): WIN32_LEAN_AND_MEAN does NOT exclude minwindef.h
    // which defines #define STRICT 1. Also winbase.h defines #define IGNORE 0.
    // wingdi.h defines #define ERROR 0.
    // These conflict with the error handling module enum members.
    #ifdef IGNORE
        #undef IGNORE
    #endif
    #ifdef STRICT
        #undef STRICT
    #endif
    #ifdef ERROR
        #undef ERROR
    #endif
#endif

// VULKAN_STANDALONE: use standalone type stubs
    #include "vulkan_standalone.hpp"

    // vulkanConfig.H must be included for VulkanConfig class definition
    // (its VULKAN_STANDALONE path includes vulkanStandalone.H without conflict)
    #include "vulkan_config.hpp"

    // Define Foam_Info_Instance for Info output (before vulkanConfig.H uses it)
    class FoamConfigStdoutStream : public Foam::Ostream
    {
    public:
        ~FoamConfigStdoutStream() { std::cout << oss_.str(); }
    };
    static FoamConfigStdoutStream FoamConfigInfo_Instance;
    Foam::Ostream& Foam_Info_Instance = FoamConfigInfo_Instance;

    // Foam::Sout — null output stream
    class FoamConfigNullStream : public Foam::Sout
    {
    public:
        template<class T>
        FoamConfigNullStream& operator<<(const T&) { return *this; }
        FoamConfigNullStream& operator<<(Foam::Ostream& (*)(Foam::Ostream&)) { return *this; }
        FoamConfigNullStream& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
    };
    static FoamConfigNullStream FoamConfigSout_Instance;
    Foam::Sout& Foam::Sout = FoamConfigSout_Instance;


#include <cstdlib>
#include <fstream>

// * * * * * * * * * * * * * * Static Data Members * * * * * * * * * * * * * //

namespace Foam
{

// Singleton instance
const VulkanConfig& VulkanConfig::instance()
{
    static VulkanConfig inst;
    return inst;
}


// * * * * * * * * * * * * * * Helper Functions * * * * * * * * * * * * * * //

std::string VulkanConfig::getEnv(const char* name)
{
#ifdef _WIN32
    char buffer[4096];
    DWORD result = GetEnvironmentVariableA(name, buffer, sizeof(buffer));
    if (result > 0 && result < sizeof(buffer))
    {
        return std::string(buffer);
    }
    return std::string();
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string();
#endif
}


bool VulkanConfig::hasEnv(const char* name)
{
    return !getEnv(name).empty();
}


// * * * * * * * * * * * * * * Constructor * * * * * * * * * * * * * * * * //

VulkanConfig::VulkanConfig()
:
    loaded_(false)
{
    // Determine configuration file path
    // Priority: VKS_USER_LIBBIN > VKS_LIBBIN > current directory

    fileName userLibbin = getEnv("VKS_USER_LIBBIN");
    if (!userLibbin.empty())
    {
        configFile_ = userLibbin / "vulkanSolver.cfg";
    }
    else
    {
        fileName libbin = getEnv("VKS_LIBBIN");
        if (!libbin.empty())
        {
            configFile_ = libbin / "vulkanSolver.cfg";
        }
        else
        {
            configFile_ = "vulkanSolver.cfg";
        }
    }
}


// * * * * * * * * * * * * * * Member Functions * * * * * * * * * * * * * * //

void VulkanConfig::loadFromFile() const
{
    // In VULKAN_STANDALONE mode, we use std::ifstream instead of IFstream
    if (!isFile(configFile_))
    {
        return;
    }

    std::ifstream is(configFile_.c_str());
    if (!is.is_open())
    {
        return;
    }

    std::string line;
    while (std::getline(is, line))
    {
        // Skip comments and empty lines
        if (line.empty() || line[0] == '#')
        {
            continue;
        }

        // Parse key=value
        size_t pos = line.find('=');
        if (pos != std::string::npos)
        {
            std::string key = line.substr(0, pos);
            std::string value = line.substr(pos + 1);

            // Trim whitespace
            key.erase(0, key.find_first_not_of(" \t"));
            key.erase(key.find_last_not_of(" \t") + 1);
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);

            if (!key.empty())
            {
                values_[key] = value;
            }
        }
    }
}


} // End namespace Foam

// Re-open namespace for remaining member functions
namespace Foam
{

void VulkanConfig::loadFromEnvironment() const
{
    // Map of environment variable names to config keys
    struct EnvMapping
    {
        const char* envName;
        const char* configKey;
    };

    static const EnvMapping mappings[] = {
        {"VKS_VULKAN_VERBOSE", "VULKAN_VERBOSE"},
        {"VKS_VULKAN_PHASE5", "VULKAN_PHASE5"},
        {"VULKAN_SHADER_PATH", "VULKAN_SHADER_PATH"},
        {"VULKAN_MAX_GPU_MEMORY_MB", "VULKAN_MAX_GPU_MEMORY_MB"},
        {"VULKAN_PREFERRED_GPU", "VULKAN_PREFERRED_GPU"},
        {"VULKAN_FORCE_GPU", "VULKAN_FORCE_GPU"}
    };

    for (const auto& mapping : mappings)
    {
        std::string value = getEnv(mapping.envName);
        if (!value.empty())
        {
            values_[mapping.configKey] = value;
        }
    }
}


void VulkanConfig::reload() const
{
    values_.clear();
    loaded_ = false;

    // Load from file first
    loadFromFile();

    // Environment variables override file settings
    loadFromEnvironment();

    loaded_ = true;
}


std::string VulkanConfig::getString
(
    const std::string& key,
    const std::string& defaultVal
) const
{
    if (!loaded_)
    {
        reload();
    }

    auto it = values_.find(key);
    if (it != values_.end())
    {
        return it->second;
    }

    return defaultVal;
}


int VulkanConfig::getInt(const std::string& key, int defaultVal) const
{
    std::string str = getString(key);
    if (str.empty())
    {
        return defaultVal;
    }

    try
    {
        return std::stoi(str);
    }
    catch (...)
    {
        return defaultVal;
    }
}


float VulkanConfig::getFloat(const std::string& key, float defaultVal) const
{
    std::string str = getString(key);
    if (str.empty())
    {
        return defaultVal;
    }

    try
    {
        return std::stof(str);
    }
    catch (...)
    {
        return defaultVal;
    }
}


bool VulkanConfig::getBool(const std::string& key, bool defaultVal) const
{
    std::string str = getString(key);
    if (str.empty())
    {
        return defaultVal;
    }

    // Check for common true values
    if (str == "1" || str == "true" || str == "True" || str == "TRUE" ||
        str == "yes" || str == "Yes" || str == "YES" || str == "on" || str == "On")
    {
        return true;
    }

    // Check for common false values
    if (str == "0" || str == "false" || str == "False" || str == "FALSE" ||
        str == "no" || str == "No" || str == "NO" || str == "off" || str == "Off")
    {
        return false;
    }

    return defaultVal;
}


bool VulkanConfig::hasKey(const std::string& key) const
{
    if (!loaded_)
    {
        reload();
    }

    return values_.find(key) != values_.end();
}


void VulkanConfig::set(const std::string& key, const std::string& value)
{
    values_[key] = value;
}


void VulkanConfig::print(Ostream& os) const
{
    if (!loaded_)
    {
        reload();
    }

    os << "VulkanPCG Configuration:" << nl;
    os << "  Config file: " << configFile_ << nl;
    os << "  Settings:" << nl;

    for (const auto& [key, value] : values_)
    {
        os << "    " << key << " = " << value << nl;
    }

    os << "  Derived settings:" << nl;
    os << "    verbose = " << (verbose() ? "true" : "false") << nl;
    os << "    phase5Enabled = " << (phase5Enabled() ? "true" : "false") << nl;
    os << "    forceGPU = " << (forceGPU() ? "true" : "false") << nl;
    os << "    disabled = " << (disabled() ? "true" : "false") << nl;
    os << "    shaderPath = " << shaderPath() << nl;
    os << "    maxGPUMemoryMB = " << maxGPUMemoryMB() << nl;
    os << "    preferredGPU = " << preferredGPU() << nl;
}


fileName VulkanConfig::resolveShaderPath(const word& shaderName) const
{
    // 1. Check explicit shader path setting
    std::string explicitPath = shaderPath();
    if (!explicitPath.empty())
    {
        fileName path = fileName(explicitPath) / shaderName;
        if (isFile(path))
        {
            return path;
        }
    }

    // 2. Check standard locations
    // Priority: VKS_USER_LIBBIN > VKS_LIBBIN > current directory

    fileName userLibbin = getEnv("VKS_USER_LIBBIN");
    if (!userLibbin.empty())
    {
        fileName path = userLibbin / "vulkanSolver_shaders" / shaderName;
        if (isFile(path))
        {
            return path;
        }
    }

    fileName libbin = getEnv("VKS_LIBBIN");
    if (!libbin.empty())
    {
        fileName path = libbin / "vulkanSolver_shaders" / shaderName;
        if (isFile(path))
        {
            return path;
        }
    }

    // 3. Check current working directory
    if (isFile(shaderName))
    {
        return shaderName;
    }

    // 4. Check shaders/ subdirectory
    fileName shadersPath = "shaders" / shaderName;
    if (isFile(shadersPath))
    {
        return shadersPath;
    }

    // Not found - return the name and let the caller handle the error
    return shaderName;
}


} // End namespace Foam

// ************************************************************************* //
