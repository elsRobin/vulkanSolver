cmake_minimum_required(VERSION 3.18)

project(VulkanSolver
    DESCRIPTION "GPU-accelerated sparse linear solvers (PCG, PBiCGStab) with Vulkan Compute"
    LANGUAGES CXX
    VERSION 1.0.0
)

# ============================================================================
# Options
# ============================================================================
option(BUILD_TEST "Build test executables" ON)
option(BUILD_BENCHMARK "Build benchmark executables" ON)
option(BUILD_SHARED_LIB "Build as shared library" OFF)

if(BUILD_SHARED_LIB)
    set(LIB_TYPE SHARED)
else()
    set(LIB_TYPE STATIC)
endif()

# ============================================================================
# C++ Standard
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================================
# Vulkan SDK (Required)
# ============================================================================
if(NOT DEFINED Vulkan_ROOT AND DEFINED ENV{VULKAN_SDK})
    set(Vulkan_ROOT $ENV{VULKAN_SDK})
endif()

if(NOT Vulkan_ROOT)
    foreach(candidate "C:/VulkanSDK" "$ENV{LOCALAPPDATA}/VulkanSDK" "E:/VulkanSDK")
        if(IS_DIRECTORY ${candidate})
            file(GLOB subdirs LIST_DIRECTORIES true "${candidate}/*")
            list(SORT subdirs COMPARE NATURAL ORDER DESCENDING)
            list(GET subdirs 0 latest_dir)
            if(latest_dir AND IS_DIRECTORY ${latest_dir})
                set(Vulkan_ROOT ${latest_dir})
            elseif(EXISTS "${candidate}/Include/vulkan.h")
                set(Vulkan_ROOT ${candidate})
            endif()
        endif()
        if(Vulkan_ROOT)
            break()
        endif()
    endforeach()
endif()

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)

message(STATUS "Vulkan SDK: ${Vulkan_ROOT}")

# ============================================================================
# Platform Settings
# ============================================================================
if(WIN32)
    add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX _CRT_SECURE_NO_WARNINGS VULKAN_STANDALONE)
    if(MSVC)
        add_compile_options(/W3 /EHsc /bigobj)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        add_compile_options(-Wall -Wextra -O2)
        add_compile_options(-std=gnu++17 -fpermissive)
        add_link_options(-static -lpthread)
    endif()
else()
    add_compile_definitions(VULKAN_STANDALONE)
    add_compile_options(-Wall -Wextra -O2)
    add_link_options(-lpthread -ldl)
endif()

# ============================================================================
# Core Library
# ============================================================================
set(VULKAN_SOLVER_SOURCES
    src/vulkan_config.cpp
    src/vulkan_blas.cpp
    src/vulkan_field_ops.cpp
    src/vulkan_halo.cpp
    src/vulkan_mesh_topology.cpp
    src/vulkan_assembler.cpp
    src/vulkan_preconditioner.cpp
    src/vulkan_pcg.cpp
    src/vulkan_pbicg.cpp
    src/vulkan_solver.cpp
    src/vulkan_standalone.cpp
)

set(VULKAN_SOLVER_HEADERS
    src/vulkan_config.hpp
    src/vulkan_blas.hpp
    src/vulkan_field_ops.hpp
    src/vulkan_halo.hpp
    src/vulkan_mesh_topology.hpp
    src/vulkan_assembler.hpp
    src/vulkan_preconditioner.hpp
    src/vulkan_pcg.hpp
    src/vulkan_pbicg.hpp
    src/vulkan_solver.hpp
    src/vulkan_standalone.hpp
    src/vulkan_compute_context.hpp
    src/csr_matrix.hpp
    src/cpu_solver.hpp
    src/vk_utils.hpp
    src/gpu_solver.hpp
)

add_library(vulkanSolver ${LIB_TYPE}
    ${VULKAN_SOLVER_SOURCES}
    ${VULKAN_SOLVER_HEADERS}
)

target_include_directories(vulkanSolver
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${Vulkan_INCLUDE_DIRS}
)

target_link_libraries(vulkanSolver
    PRIVATE Vulkan::Vulkan
    PRIVATE Threads::Threads
)

# ============================================================================
# SPIR-V Shaders (install alongside library)
# ============================================================================
file(GLOB SPIRV_FILES "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.spv")
list(LENGTH SPIRV_FILES SPV_COUNT)
message(STATUS "Found ${SPV_COUNT} SPIR-V shaders in shaders/")

# ============================================================================
# Test Executables
# ============================================================================
if(BUILD_TEST)
    set(TEST_NAMES
        test_runner
        test_vulkan_blas
        test_spmv_standalone
        test_spmv_debug
        test_spmv_fixed
        test_spmv_csr
        test_vulkan_minimal
        test_field_ops
        test_blas_mini
        test_ilu_mini
        test_block_diag_mini
        test_precond_mini
        test_assemble_mini
        test_pbicg_kernel
        test_pbicg_debug
        test_pbicg_diag
        test_bicgstab_ab
        test_solver_mini
        test_cg_diag1iter
        test_dot_only
    )

    foreach(test_name ${TEST_NAMES})
        set(src_file "test/${test_name}.cpp")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            add_executable(${test_name} ${src_file})
            target_link_libraries(${test_name} PRIVATE vulkanSolver)
            target_include_directories(${test_name} PRIVATE ${Vulkan_INCLUDE_DIRS})
            target_compile_definitions(${test_name} PRIVATE VULKAN_STANDALONE)
        endif()
    endforeach()
endif()

# ============================================================================
# Benchmark Executables
# ============================================================================
if(BUILD_BENCHMARK)
    set(BENCH_NAMES benchmark_gpu benchmark_runner verify_results)
    foreach(bench_name ${BENCH_NAMES})
        set(src_file "benchmark/${bench_name}.cpp")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}")
            add_executable(${bench_name} ${src_file})
            target_link_libraries(${bench_name} PRIVATE vulkanSolver)
            target_include_directories(${bench_name} PRIVATE ${Vulkan_INCLUDE_DIRS})
        endif()
    endforeach()
endif()

# ============================================================================
# Summary
# ============================================================================
message(STATUS "Build type: ${LIB_TYPE}")
message(STATUS "Tests: ${BUILD_TEST}")
message(STATUS "Benchmarks: ${BUILD_BENCHMARK}")
