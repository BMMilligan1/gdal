/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  MLX device management -- lazy context init, device query.
 *           Dramatically simplified vs CUDA: Apple Silicon unified memory
 *           means no GPU malloc/free/memcpy/streams are needed.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdal_mlx_priv.h"

#include <mlx/mlx.h>
#include <cstring>
#include <mutex>
#include <sys/sysctl.h>

/* -------------------------------------------------------------------- */
/*                    Singleton state                                   */
/* -------------------------------------------------------------------- */

static std::mutex g_mutex;
static bool g_bInitAttempted = false;
static bool g_bInitSucceeded = false;
static GDALMLXPluginInfo g_info;

/* -------------------------------------------------------------------- */
/*                  GDALMLXDeviceInit (internal)                        */
/* -------------------------------------------------------------------- */

bool GDALMLXDeviceInit()
{
    std::lock_guard<std::mutex> lock(g_mutex);

    if (g_bInitAttempted)
        return g_bInitSucceeded;
    g_bInitAttempted = true;

    // Check that Metal backend is available
    if (!mlx::core::metal::is_available())
        return false;

    // Fill info struct
    memset(&g_info, 0, sizeof(g_info));
    g_info.nABIVersion = GDAL_MLX_ABI_VERSION;
    g_info.nDeviceCount = 1; // Always 1 on Apple Silicon

    // MLX version
#if defined(MLX_VERSION_MAJOR) && defined(MLX_VERSION_MINOR)
    g_info.nMLXVersion = MLX_VERSION_MAJOR * 100 + MLX_VERSION_MINOR;
#else
    g_info.nMLXVersion = 0;
#endif

    // Query chip name via sysctl
    {
        char brand[256];
        size_t len = sizeof(brand);
        memset(brand, 0, sizeof(brand));
        if (sysctlbyname("machdep.cpu.brand_string", brand, &len, nullptr,
                         0) == 0)
        {
            strncpy(g_info.szDeviceName, brand,
                    sizeof(g_info.szDeviceName) - 1);
            g_info.szDeviceName[sizeof(g_info.szDeviceName) - 1] = '\0';
        }
        else
        {
            strncpy(g_info.szDeviceName, "Apple Silicon (unknown)",
                    sizeof(g_info.szDeviceName) - 1);
        }
    }

    // Query total unified memory (system RAM = GPU memory on Apple Silicon)
    {
        uint64_t memsize = 0;
        size_t len = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0)
        {
            g_info.nTotalMem = static_cast<size_t>(memsize);
        }
        else
        {
            g_info.nTotalMem = 0;
        }
    }

    // Query GPU core count (approximation via performance CPU count)
    {
        int coreCount = 0;
        size_t len = sizeof(coreCount);
        if (sysctlbyname("hw.perflevel0.logicalcpu", &coreCount, &len,
                         nullptr, 0) == 0)
        {
            g_info.nGPUCoreCount = coreCount;
        }
        else
        {
            g_info.nGPUCoreCount = 0;
        }
    }

    // Verify Metal backend with a trivial operation
    try
    {
        auto arr = mlx::core::ones({2, 2});
        mlx::core::eval(arr);
    }
    catch (...)
    {
        return false;
    }

    g_bInitSucceeded = true;
    return true;
}

/* -------------------------------------------------------------------- */
/*                   Public query functions                             */
/* -------------------------------------------------------------------- */

bool GDALMLXIsAvailable()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_bInitSucceeded;
}

const GDALMLXPluginInfo *GDALMLXGetInfo()
{
    return g_bInitSucceeded ? &g_info : nullptr;
}
