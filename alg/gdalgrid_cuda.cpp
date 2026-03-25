/******************************************************************************
 *
 * Project:  GDAL Grid API
 * Purpose:  CUDA GPU dispatch layer for IDW grid interpolation -- loads
 *           libgdal_cuda via CPLGetSymbol, marshals data to/from the GPU
 *           plugin.  Pure C++ -- no CUDA headers.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdalgrid_cuda.h"

#include "cpl_conv.h"
#include "cpl_error.h"
#include "cpl_multiproc.h"
#include "cpl_string.h"
#include "gdal.h"
#include "gdal_alg.h"

// The C ABI header -- no CUDA dependency
#include "../cuda/gdal_cuda_api.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

/* -------------------------------------------------------------------- */
/*                    Plugin function pointer cache                     */
/* -------------------------------------------------------------------- */

static std::mutex g_cudaGridPluginMutex;
static bool g_bGridPluginLoadAttempted = false;
static bool g_bGridPluginAvailable = false;

static GDALCUDAPluginProbeFn g_pfnGridProbe = nullptr;
static GDALCUDAGridIDWFn g_pfnGridIDW = nullptr;

/* -------------------------------------------------------------------- */
/*                    LoadCUDAGridPlugin (internal)                      */
/* -------------------------------------------------------------------- */

static bool LoadCUDAGridPlugin()
{
    std::lock_guard<std::mutex> lock(g_cudaGridPluginMutex);

    if (g_bGridPluginLoadAttempted)
        return g_bGridPluginAvailable;
    g_bGridPluginLoadAttempted = true;

    const char *pszLib =
        CPLGetConfigOption("GDAL_CUDA_PLUGIN", GDAL_CUDA_PLUGIN_NAME);

    // Load probe function
    g_pfnGridProbe = reinterpret_cast<GDALCUDAPluginProbeFn>(
        CPLGetSymbol(pszLib, GDAL_CUDA_SYMBOL_PROBE));
    if (!g_pfnGridProbe)
    {
        CPLDebug("GRID_CUDA", "Cannot load %s from %s",
                 GDAL_CUDA_SYMBOL_PROBE, pszLib);
        return false;
    }

    // Probe device
    GDALCUDAPluginInfo pluginInfo;
    memset(&pluginInfo, 0, sizeof(pluginInfo));
    int nRet = g_pfnGridProbe(&pluginInfo);
    if (nRet != 0)
    {
        CPLDebug("GRID_CUDA", "GDALCUDAPluginProbe() returned %d", nRet);
        return false;
    }

    // ABI version check
    if (pluginInfo.nABIVersion != GDAL_CUDA_ABI_VERSION)
    {
        CPLError(CE_Warning, CPLE_AppDefined,
                 "CUDA plugin ABI version %d does not match expected %d",
                 pluginInfo.nABIVersion, GDAL_CUDA_ABI_VERSION);
        return false;
    }

    // Load grid IDW function
    g_pfnGridIDW = reinterpret_cast<GDALCUDAGridIDWFn>(
        CPLGetSymbol(pszLib, GDAL_CUDA_SYMBOL_GRID_IDW));
    if (!g_pfnGridIDW)
    {
        CPLDebug("GRID_CUDA", "Cannot load %s", GDAL_CUDA_SYMBOL_GRID_IDW);
        return false;
    }

    g_bGridPluginAvailable = true;

    CPLDebug("GRID_CUDA",
             "CUDA grid plugin loaded: device=%s, memory=%lu MB, compute=%d.%d",
             pluginInfo.szDeviceName,
             static_cast<unsigned long>(pluginInfo.nTotalMem / (1024 * 1024)),
             pluginInfo.nComputeMajor, pluginInfo.nComputeMinor);

    return true;
}

/* -------------------------------------------------------------------- */
/*                    GDALGridCUDAIsAvailable                            */
/* -------------------------------------------------------------------- */

bool GDALGridCUDAIsAvailable(GDALGridAlgorithm eAlgorithm,
                             const void *poOptions, uint32_t nPoints,
                             uint32_t nXSize, uint32_t nYSize)
{
    // Master switch
    if (!CPLTestBool(CPLGetConfigOption("GDAL_USE_CUDA", "NO")))
        return false;

    // Only IDW power=2, no smoothing, no search radius is supported by GPU
    if (eAlgorithm != GGA_InverseDistanceToAPower)
        return false;

    const auto *poPower =
        static_cast<const GDALGridInverseDistanceToAPowerOptions *>(poOptions);

    // GPU kernel only supports power=2, no smoothing, no search radius
    if (poPower->dfPower != 2.0 || poPower->dfSmoothing != 0.0 ||
        poPower->dfRadius1 != 0.0 || poPower->dfRadius2 != 0.0)
        return false;

    // Minimum pixel threshold
    const int nMinPixels =
        atoi(CPLGetConfigOption("GDAL_CUDA_MIN_PIXELS", "65536"));
    const int64_t nGridPixels = static_cast<int64_t>(nXSize) * nYSize;
    if (nGridPixels < nMinPixels)
        return false;

    // Guard against int overflow in GPU kernel (nGridW * nGridH must fit in int)
    if (nGridPixels > std::numeric_limits<int>::max())
        return false;

    // Minimum point count threshold
    if (nPoints < 2)
        return false;

    return LoadCUDAGridPlugin();
}

/* -------------------------------------------------------------------- */
/*                    GDALGridCUDAPerformIDW                             */
/* -------------------------------------------------------------------- */

CPLErr GDALGridCUDAPerformIDW(const void * /* poOptions */, uint32_t nPoints,
                              const double *padfX, const double *padfY,
                              const double *padfZ, double dfXMin,
                              double dfYMin, double dfDeltaX, double dfDeltaY,
                              uint32_t nXSize, uint32_t nYSize,
                              GDALDataType eType, void *pData,
                              GDALProgressFunc pfnProgress,
                              void *pProgressArg)
{
    if (!g_pfnGridIDW)
    {
        CPLError(CE_Failure, CPLE_AppDefined,
                 "CUDA grid IDW function not loaded");
        return CE_Failure;
    }

    CPLDebug("GRID_CUDA", "GPU grid IDW: %ux%u grid, %u points", nXSize,
             nYSize, nPoints);

    const size_t nGridPixels = static_cast<size_t>(nXSize) * nYSize;

    // Allocate float32 output buffer for GPU (GPU always outputs float32)
    std::vector<float> aGridFloat;
    try
    {
        aGridFloat.resize(nGridPixels);
    }
    catch (const std::bad_alloc &)
    {
        CPLError(CE_Warning, CPLE_OutOfMemory,
                 "Cannot allocate GPU grid output buffer");
        return CE_Failure;
    }

    // Marshal parameters for GPU plugin
    GDALCUDAGridIDWParams params;
    memset(&params, 0, sizeof(params));
    params.dfPower = 2.0;
    params.dfSmoothing = 0.0;
    params.nPoints = nPoints;
    params.padfX = padfX;
    params.padfY = padfY;
    params.padfZ = padfZ;
    params.nGridXSize = static_cast<int>(nXSize);
    params.nGridYSize = static_cast<int>(nYSize);
    // Shift origin to grid node centers: the CPU path computes at
    // (dfXMin + (iX+0.5)*dfDeltaX), but the GPU kernel uses (dfXMin + iX*dfDeltaX).
    // Pre-adding half a pixel here matches CPU behaviour without changing the CUDA ABI.
    params.dfXMin = dfXMin + 0.5 * dfDeltaX;
    params.dfYMin = dfYMin + 0.5 * dfDeltaY;
    params.dfDeltaX = dfDeltaX;
    params.dfDeltaY = dfDeltaY;
    params.pafGrid = aGridFloat.data();

    // Report initial progress
    if (pfnProgress && !pfnProgress(0.0, "", pProgressArg))
    {
        CPLError(CE_Failure, CPLE_UserInterrupt, "User terminated");
        return CE_Failure;
    }

    // Call GPU kernel
    int nRet = g_pfnGridIDW(&params);
    if (nRet != 0)
    {
        CPLError(CE_Warning, CPLE_AppDefined,
                 "CUDA grid IDW failed (error %d), falling back to CPU", nRet);
        return CE_Failure;
    }

    // Convert float32 GPU output to the requested data type
    // The GPU kernel always produces float32 results
    GDALCopyWords(aGridFloat.data(), GDT_Float32, sizeof(float), pData, eType,
                  GDALGetDataTypeSizeBytes(eType),
                  static_cast<int>(nGridPixels));

    // Report completion
    if (pfnProgress)
        pfnProgress(1.0, "", pProgressArg);

    return CE_None;
}
