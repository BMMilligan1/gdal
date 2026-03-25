# CMake4GDAL project is distributed under MIT license. See accompanying file
# LICENSE.txt.
#
# Build configuration for libgdal_mlx.dylib -- the MLX/Metal GPU acceleration
# plugin for Apple Silicon.  This is an independent shared library with NO
# compile-time dependency on GDAL core.  It communicates with GDAL through a
# versioned C ABI defined in gdal_mlx_api.h.
#
# MLX uses Apple Silicon unified memory -- no GPU malloc/free/memcpy needed.
#
# Usage:
#   cmake -DGDAL_BUILD_MLX=ON ..
#
# The resulting libgdal_mlx.dylib links against:
#   - MLX (C++ array framework for Apple Silicon)
#   - Metal.framework
#   - Foundation.framework

cmake_minimum_required(VERSION 3.18)

# --------------------------------------------------------------------------
# macOS only guard
# --------------------------------------------------------------------------
if(NOT APPLE)
    message(STATUS "MLX plugin is macOS-only -- skipping")
    return()
endif()

project(gdal_mlx LANGUAGES CXX)

# --------------------------------------------------------------------------
# Find MLX
# --------------------------------------------------------------------------
find_package(MLX CONFIG QUIET)

if(NOT MLX_FOUND)
    # Fallback to pkg-config
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(MLX mlx)
    endif()
endif()

if(NOT MLX_FOUND AND NOT MLX_LIBRARIES)
    message(STATUS "MLX not found -- skipping gdal_mlx plugin")
    return()
endif()

# --------------------------------------------------------------------------
# Plugin shared library
# --------------------------------------------------------------------------
add_library(gdal_mlx SHARED
    gdal_mlx_device.cpp
    gdal_mlx_warp.cpp
    gdal_mlx_grid.cpp
    gdal_mlx_api.cpp
    gdal_mlx_dem.cpp
)

# The API header is pure C -- no MLX headers needed by consumers
target_include_directories(gdal_mlx
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)

# --------------------------------------------------------------------------
# Link MLX and Apple frameworks
# --------------------------------------------------------------------------
if(TARGET mlx::mlx)
    target_link_libraries(gdal_mlx PRIVATE mlx::mlx)
elseif(TARGET mlx)
    target_link_libraries(gdal_mlx PRIVATE mlx)
elseif(MLX_LIBRARIES)
    target_include_directories(gdal_mlx PRIVATE ${MLX_INCLUDE_DIRS})
    target_link_libraries(gdal_mlx PRIVATE ${MLX_LIBRARIES})
endif()

target_link_libraries(gdal_mlx
    PRIVATE
        "-framework Metal"
        "-framework Foundation"
)

# --------------------------------------------------------------------------
# Compiler options
# --------------------------------------------------------------------------
set_target_properties(gdal_mlx PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    # Ensure the C ABI symbols are exported
    CXX_VISIBILITY_PRESET default
    # Output name without lib prefix duplication on some platforms
    OUTPUT_NAME "gdal_mlx"
)

# C++17 for std::mutex, structured bindings, etc.
target_compile_features(gdal_mlx PRIVATE cxx_std_17)

# --------------------------------------------------------------------------
# Install
# --------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS gdal_mlx
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES gdal_mlx_api.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
