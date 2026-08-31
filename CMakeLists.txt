# =============================================================================
# Basic Configuration
# =============================================================================

# Minimum required CMake version
cmake_minimum_required(VERSION 3.18)

# Set policy to avoid compiler ID conflicts
cmake_policy(SET CMP0069 NEW)

# Project settings
set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose Release or Debug")
option(GMPM_HEADLESS "Build without OpenGL, GLUT, GLEW, textures, or render code" OFF)
# Target CUDA architecture, overridable on the command line
# (e.g. -DCUDA_ARCHITECTURES=89). SM86 = Ampere (RTX 30xx series).
set(CUDA_ARCHITECTURES 86 CACHE STRING "Target CUDA architectures")

# Initialize project with C++ and CUDA languages
project(gpu_mpm LANGUAGES CXX CUDA)

# =============================================================================
# Language Standards Configuration
# =============================================================================

# Set C++17 standard with strict compliance
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Set CUDA 17 standard
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# =============================================================================
# Dependency Management
# =============================================================================

# Find CUDA Toolkit with required components
find_package(CUDAToolkit REQUIRED)

# Find third-party dependencies
find_package(Eigen3 REQUIRED)    # Linear algebra library
if(NOT GMPM_HEADLESS)
    find_package(GLEW REQUIRED)      # OpenGL Extension Wrangler
    find_package(GLUT REQUIRED)      # OpenGL Utility Toolkit
    find_package(OpenGL REQUIRED)    # Open Graphics Library
endif()

# =============================================================================
# Target Configuration
# =============================================================================

# Create main executable target
add_executable(gmpm)

# Set CUDA-specific target properties
set_target_properties(gmpm PROPERTIES
    CUDA_EXTENSIONS OFF                    # Disable CUDA compiler extensions
    CUDA_SEPARABLE_COMPILATION ON          # Enable separate compilation
    CUDA_RESOLVE_DEVICE_SYMBOLS ON         # Resolve device symbols at link time
    CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES} # Target CUDA architecture
)

# =============================================================================
# Source File Management
# =============================================================================

# Recursively collect all CUDA and C++ source files from GPU_MPM directory
file(GLOB_RECURSE gmpm_SOURCE CONFIGURE_DEPENDS 
    "GPU_MPM/*.cu"     # CUDA source files
    "GPU_MPM/*.cpp"    # C++ source files
)

# Recursively collect all header files from GPU_MPM directory
file(GLOB_RECURSE gmpm_HEADER CONFIGURE_DEPENDS 
    "GPU_MPM/*.h"      # C header files
    "GPU_MPM/*.cuh"    # CUDA header files
    "GPU_MPM/*.hpp"    # C++ header files
    "GPU_MPM/*.inl"    # Inline files
    "GPU_MPM/*.inc"    # Include files
)

# Entry points and all rendering/texture sources are selected explicitly.  A
# headless build must not even compile those translation units.
list(FILTER gmpm_SOURCE EXCLUDE REGEX "[/\\]render[/\\]")
list(FILTER gmpm_SOURCE EXCLUDE REGEX "[/\\]third_party[/\\]lodepng[/\\]")
list(FILTER gmpm_SOURCE EXCLUDE REGEX "[/\\]app[/\\]headless_main\\.cpp$")
list(FILTER gmpm_HEADER EXCLUDE REGEX "[/\\]render[/\\]")
list(FILTER gmpm_HEADER EXCLUDE REGEX "[/\\]third_party[/\\]lodepng[/\\]")

if(GMPM_HEADLESS)
    list(APPEND gmpm_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/GPU_MPM/app/headless_main.cpp")
else()
    file(GLOB_RECURSE gmpm_RENDER_SOURCE CONFIGURE_DEPENDS
        "GPU_MPM/render/*.cpp"
        "GPU_MPM/render/*.cu"
        "GPU_MPM/third_party/lodepng/*.cpp")
    file(GLOB_RECURSE gmpm_RENDER_HEADER CONFIGURE_DEPENDS
        "GPU_MPM/render/*.h"
        "GPU_MPM/render/*.cuh"
        "GPU_MPM/third_party/lodepng/*.h")
    list(APPEND gmpm_SOURCE ${gmpm_RENDER_SOURCE})
    list(APPEND gmpm_HEADER ${gmpm_RENDER_HEADER})
endif()

# Setting.h changes the ABI of every translation unit when T switches between
# float and double.  Some Ninja/MSVC installations do not track localized
# /showIncludes output reliably, so make that dependency explicit and also
# change every compile command when the selected precision changes.
set(gmpm_SETTING_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/GPU_MPM/core/Setting.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${gmpm_SETTING_HEADER}")
file(STRINGS "${gmpm_SETTING_HEADER}" gmpm_DOUBLE_PRECISION_LINE
    REGEX "^[ \t]*#[ \t]*define[ \t]+DOUBLE_PRECISION([ \t]|$)")
if(gmpm_DOUBLE_PRECISION_LINE)
    set(gmpm_PRECISION_IS_DOUBLE 1)
    set(gmpm_PRECISION_NAME "double")
else()
    set(gmpm_PRECISION_IS_DOUBLE 0)
    set(gmpm_PRECISION_NAME "float")
endif()
foreach(gmpm_source IN LISTS gmpm_SOURCE)
    set_property(SOURCE "${gmpm_source}" APPEND PROPERTY
        OBJECT_DEPENDS "${gmpm_SETTING_HEADER}")
endforeach()

# Add all collected sources to the target
target_sources(gmpm PRIVATE ${gmpm_SOURCE} ${gmpm_HEADER})

# =============================================================================
# Include Directories
# =============================================================================

# Set include directories for the target
target_include_directories(gmpm PRIVATE 
    "GPU_MPM/"                 # Main source directory
    ${Eigen3_INCLUDE_DIRS}     # Eigen3 include directories
)

# =============================================================================
# Compile Definitions
# =============================================================================

# Set preprocessor definitions
target_compile_definitions(gmpm PRIVATE 
    gmpm_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/Assets/"    # Assets directory path
    gmpm_OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/Output/"    # Output directory path
    GMPM_PRECISION_IS_DOUBLE=${gmpm_PRECISION_IS_DOUBLE}
    GMPM_HEADLESS=$<BOOL:${GMPM_HEADLESS}>
)

# =============================================================================
# Library Linking
# =============================================================================

# Link CUDA libraries (only the runtime is used; thrust is header-only)
target_link_libraries(gmpm PRIVATE
    CUDA::cudart      # CUDA runtime library
)

# Link math in every mode; graphics exist only in the CUDA-OpenGL build.
target_link_libraries(gmpm PRIVATE
    Eigen3::Eigen     # Eigen3 library
)
if(NOT GMPM_HEADLESS)
    target_link_libraries(gmpm PRIVATE
        GLUT::GLUT
        GLEW::GLEW
        OpenGL::GL
    )
endif()

# =============================================================================
# Compiler Options
# =============================================================================

# Set CUDA-specific compiler options
target_compile_options(gmpm PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:  # Apply only to CUDA files
        # Do not enable --use_fast_math: the float SVD/plasticity path needs
        # IEEE division, square root, denormals, and device-safe math dispatch.
        -lineinfo                # Generate line information for profiling
        --ptxas-options=-allow-expensive-optimizations=true,-v  # PTX assembler options
        --extended-lambda        # Enable extended lambda support
        --expt-relaxed-constexpr # Enable relaxed constexpr support
        --default-stream=per-thread  # Use per-thread default stream
    >
)

# CUDA 13.x's CCCL headers require MSVC's standard-conforming preprocessor.
# Older CUDA/MSVC combinations also accept this option.
if(MSVC)
    target_compile_options(gmpm PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
endif()

# =============================================================================
# IDE Support and Organization
# =============================================================================

# Organize source files in IDE projects
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${gmpm_SOURCE})
source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${gmpm_HEADER})

# =============================================================================
# Configuration Summary
# =============================================================================

# Display configuration information
message(STATUS "Project: GPU_MPM")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA architectures: ${CUDA_ARCHITECTURES}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "Scalar precision: ${gmpm_PRECISION_NAME}")
if(GMPM_HEADLESS)
    message(STATUS "Application mode: headless (render sources and dependencies excluded)")
else()
    message(STATUS "Application mode: CUDA-OpenGL interoperability")
endif()
message(STATUS "Source files found: ${gmpm_SOURCE}")
message(STATUS "Header files found: ${gmpm_HEADER}")
