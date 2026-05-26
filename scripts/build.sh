#!/bin/bash
# ============================================================================
# VulkanSolver CMake Build Script for Linux/macOS
# ============================================================================
# Prerequisites:
#   1. CMake >= 3.18
#   2. Vulkan SDK - install via system package manager or LunarG
#      Ubuntu/Debian: apt install libvulkan-dev glslang-tools
#      Fedora/RHEL:   dnf install vulkan-loader-devel glslang
#      Arch:          pacman -S vulkan-headers glslang
#      macOS:         brew install glslang vulkan-loader
#
# Usage:
#   chmod +x build.sh
#   ./build.sh [--clean] [--test] [--shared] [--ninja]
# ============================================================================

set -euo pipefail

# Default settings
CLEAN=""
BUILD_TEST="ON"
BUILD_SHARED="OFF"
GENERATOR="Unix Makefiles"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --clean)  CLEAN=1; shift ;;
        --test)   BUILD_TEST="ON"; shift ;;
        --shared) BUILD_SHARED="ON"; shift ;;
        --ninja)  GENERATOR="Ninja"; shift ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--clean] [--test] [--shared] [--ninja]"
            exit 1
            ;;
    esac
done

# Check Vulkan SDK
if [[ -z "${VULKAN_SDK:-}" ]]; then
    if [[ -d "/usr" ]]; then
        # Linux typically has headers in /usr
        export VULKAN_SDK=""
    elif [[ -d "/opt/VulkanSDK" ]]; then
        # LunarG SDK on Linux
        export VULKAN_SDK=$(ls -d /opt/VulkanSDK/1.* 2>/dev/null | tail -1)
    fi
fi

if [[ -n "${VULKAN_SDK}" ]]; then
    echo "Using Vulkan SDK: ${VULKAN_SDK}"
else
    echo "Using system Vulkan SDK"
fi

# Check for glslangValidator
if ! command -v glslangvalidator &> /dev/null && [[ -z "${VULKAN_SDK}" ]]; then
    echo "WARNING: glslangvalidator not found. SPIR-V compilation may fail."
    echo "Install via: apt install glslang-tools"
fi

# Setup build directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

if [[ "${CLEAN}" == "1" ]]; then
    echo "Cleaning build directory..."
    rm -rf "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# Configure
echo "Configuring VulkanSolver..."
cmake_args=(
    -G "${GENERATOR}"
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_TEST="${BUILD_TEST}"
    -DBUILD_SHARED_LIB="${BUILD_SHARED}"
    -DEMBED_SPIRV=ON
    -DCMAKE_INSTALL_PREFIX="${SCRIPT_DIR}/install"
)

if [[ -n "${VULKAN_SDK}" ]]; then
    cmake_args+=(-DVULKAN_SDK="${VULKAN_SDK}")
fi

cmake "${SCRIPT_DIR}" "${cmake_args[@]}"

# Build
echo ""
echo "Building VulkanSolver..."
cmake --build . --parallel

echo ""
echo "Build completed successfully!"
echo ""
echo "To run tests:"
echo "  cd ${BUILD_DIR}"
echo "  ./bin/test/testVulkanSolver"
echo ""
echo "To install:"
echo "  cmake --install . --prefix ${SCRIPT_DIR}/install"
