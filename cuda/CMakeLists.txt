# CMake4GDAL project is distributed under MIT license. See accompanying file
# LICENSE.txt.
#
# Build configuration for libgdal_cuda.so -- the CUDA/NPP GPU acceleration
# plugin.  This is an independent shared library with NO compile-time
# dependency on GDAL core.  It communicates with GDAL through a versioned
# C ABI defined in gdal_cuda_api.h.
#
# Usage:
#   cmake -DGDAL_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;100" ..
#
# The resulting libgdal_cuda.so links against:
#   - CUDA Runtime (cudart)
#   - NPP (nppc, nppig, nppif)  -- for nppiRemap and friends

cmake_minimum_required(VERSION 3.18) # CUDA as a first-class language

project(gdal_cuda LANGUAGES CXX CUDA)

# --------------------------------------------------------------------------
# Find CUDA Toolkit (provides NPP libraries)
# --------------------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)

# --------------------------------------------------------------------------
# Default CUDA architectures if not specified
# --------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  # SM 75 (Turing), 80 (Ampere), 86 (GA102), 89 (Ada), 100 (Blackwell)
  set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;100")
endif()

# --------------------------------------------------------------------------
# Plugin shared library
# --------------------------------------------------------------------------
add_library(gdal_cuda SHARED
    gdal_cuda_device.cpp
    gdal_cuda_warp.cpp
    gdal_cuda_api.cpp
    gdal_cuda_grid.cu
    gdal_cuda_dem.cu
)

# The API header is pure C -- no CUDA headers needed by consumers
target_include_directories(gdal_cuda
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    PRIVATE ${CUDAToolkit_INCLUDE_DIRS}
)

# --------------------------------------------------------------------------
# Link NPP and CUDA Runtime
# --------------------------------------------------------------------------
target_link_libraries(gdal_cuda
    PRIVATE
        CUDA::cudart
        CUDA::nppc       # NPP core
        CUDA::nppig      # NPP image geometry (nppiRemap, nppiResize)
        CUDA::nppif      # NPP image filtering
)

# --------------------------------------------------------------------------
# Compiler options
# --------------------------------------------------------------------------
set_target_properties(gdal_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    # Ensure the C ABI symbols are exported
    CXX_VISIBILITY_PRESET default
    CUDA_VISIBILITY_PRESET default
    # Output name without lib prefix duplication on some platforms
    OUTPUT_NAME "gdal_cuda"
)

# C++17 for std::mutex, thread_local, etc.
target_compile_features(gdal_cuda PRIVATE cxx_std_17)

# Suppress some nvcc warnings that are noisy but harmless
target_compile_options(gdal_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# --------------------------------------------------------------------------
# Install
# --------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS gdal_cuda
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES gdal_cuda_api.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
