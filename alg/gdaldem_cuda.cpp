/******************************************************************************
 *
 * Project:  GDAL DEM Utilities
 * Purpose:  CUDA GPU dispatch layer for DEM processing -- loads
 *           libgdal_cuda via CPLGetSymbol, marshals data to/from the GPU
 *           plugin.  Pure C++ -- no CUDA headers.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdaldem_cuda.h"

#include "cpl_conv.h"
#include "cpl_error.h"
#include "cpl_multiproc.h"
#include "cpl_string.h"
#include "gdal.h"
#include "gdal_priv.h"

// The C ABI header -- no CUDA dependency
#include "../cuda/gdal_cuda_api.h"

#include <cstring>
#include <mutex>
#include <vector>

/* -------------------------------------------------------------------- */
/*                    Plugin function pointer cache                     */
/* -------------------------------------------------------------------- */

static std::mutex g_cudaDEMPluginMutex;
static bool g_bDEMPluginLoadAttempted = false;
static bool g_bDEMPluginAvailable = false;

static GDALCUDAPluginProbeFn g_pfnDEMProbe = nullptr;
static GDALCUDADEMProcessFn g_pfnDEMProcess = nullptr;

/* -------------------------------------------------------------------- */
/*                   LoadCUDADEMPlugin (internal)                       */
/* -------------------------------------------------------------------- */

static bool LoadCUDADEMPlugin()
{
    std::lock_guard<std::mutex> lock(g_cudaDEMPluginMutex);

    if (g_bDEMPluginLoadAttempted)
        return g_bDEMPluginAvailable;
    g_bDEMPluginLoadAttempted = true;

    const char *pszLib =
        CPLGetConfigOption("GDAL_CUDA_PLUGIN", GDAL_CUDA_PLUGIN_NAME);

    // Load probe function
    g_pfnDEMProbe = reinterpret_cast<GDALCUDAPluginProbeFn>(
        CPLGetSymbol(pszLib, GDAL_CUDA_SYMBOL_PROBE));
    if (!g_pfnDEMProbe)
    {
        CPLDebug("DEM_CUDA", "Cannot load %s from %s",
                 GDAL_CUDA_SYMBOL_PROBE, pszLib);
        return false;
    }

    // Probe device
    GDALCUDAPluginInfo pluginInfo;
    memset(&pluginInfo, 0, sizeof(pluginInfo));
    int nRet = g_pfnDEMProbe(&pluginInfo);
    if (nRet != 0)
    {
        CPLDebug("DEM_CUDA", "GDALCUDAPluginProbe() returned %d", nRet);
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

    // Load DEM function
    g_pfnDEMProcess = reinterpret_cast<GDALCUDADEMProcessFn>(
        CPLGetSymbol(pszLib, GDAL_CUDA_SYMBOL_DEM));
    if (!g_pfnDEMProcess)
    {
        CPLDebug("DEM_CUDA", "Cannot load %s", GDAL_CUDA_SYMBOL_DEM);
        return false;
    }

    g_bDEMPluginAvailable = true;

    CPLDebug("DEM_CUDA",
             "CUDA DEM plugin loaded: device=%s, memory=%lu MB, compute=%d.%d",
             pluginInfo.szDeviceName,
             static_cast<unsigned long>(pluginInfo.nTotalMem / (1024 * 1024)),
             pluginInfo.nComputeMajor, pluginInfo.nComputeMinor);

    return true;
}

/* -------------------------------------------------------------------- */
/*                    GDALDEMCUDAIsAvailable                             */
/* -------------------------------------------------------------------- */

bool GDALDEMCUDAIsAvailable(int nXSize, int nYSize)
{
    // Master switch
    if (!CPLTestBool(CPLGetConfigOption("GDAL_USE_CUDA", "NO")))
        return false;

    // GPU kernel requires at least 3x3 for stencil
    if (nXSize < 3 || nYSize < 3)
        return false;

    // Minimum pixel threshold
    const int nMinPixels =
        atoi(CPLGetConfigOption("GDAL_CUDA_MIN_PIXELS", "65536"));
    const int64_t nPixels = static_cast<int64_t>(nXSize) * nYSize;
    if (nPixels < nMinPixels)
        return false;

    return LoadCUDADEMPlugin();
}

/* -------------------------------------------------------------------- */
/*                     GDALDEMCUDAProcess                                */
/* -------------------------------------------------------------------- */

CPLErr GDALDEMCUDAProcess(GDALRasterBandH hSrcBand, GDALRasterBandH hDstBand,
                          GDALDEMCUDAMode eMode, double dfCellSizeX,
                          double dfCellSizeY, double dfAltitude,
                          double dfAzimuth, double dfZFactor,
                          int bAngleAsAzimuth, int nSlopeFormat,
                          float fDstNoDataValue, GDALProgressFunc pfnProgress,
                          void *pProgressArg)
{
    if (!g_pfnDEMProcess)
    {
        CPLError(CE_Failure, CPLE_AppDefined,
                 "CUDA DEM function not loaded");
        return CE_Failure;
    }

    const int nXSize = GDALGetRasterBandXSize(hSrcBand);
    const int nYSize = GDALGetRasterBandYSize(hSrcBand);
    const size_t nPixels = static_cast<size_t>(nXSize) * nYSize;

    CPLDebug("DEM_CUDA", "GPU DEM processing: %dx%d, mode=%d", nXSize, nYSize,
             static_cast<int>(eMode));

    // Allocate input and output buffers
    std::vector<float> afInput;
    std::vector<float> afOutput;
    try
    {
        afInput.resize(nPixels);
        afOutput.resize(nPixels);
    }
    catch (const std::bad_alloc &)
    {
        CPLError(CE_Warning, CPLE_OutOfMemory,
                 "Cannot allocate DEM buffers for CUDA processing");
        return CE_Failure;
    }

    // Read entire source band as Float32
    if (GDALRasterIO(hSrcBand, GF_Read, 0, 0, nXSize, nYSize, afInput.data(),
                     nXSize, nYSize, GDT_Float32, 0, 0) != CE_None)
    {
        CPLError(CE_Failure, CPLE_AppDefined,
                 "Failed to read source band for CUDA DEM processing");
        return CE_Failure;
    }

    // Report initial progress
    if (pfnProgress && !pfnProgress(0.0, "", pProgressArg))
    {
        CPLError(CE_Failure, CPLE_UserInterrupt, "User terminated");
        return CE_Failure;
    }

    // Marshal parameters for GPU plugin
    GDALCUDADEMParams params;
    memset(&params, 0, sizeof(params));

    switch (eMode)
    {
        case GDALDEM_CUDA_HILLSHADE:
            params.eMode = GDAL_CUDA_DEM_HILLSHADE;
            break;
        case GDALDEM_CUDA_SLOPE:
            params.eMode = GDAL_CUDA_DEM_SLOPE;
            break;
        case GDALDEM_CUDA_ASPECT:
            params.eMode = GDAL_CUDA_DEM_ASPECT;
            break;
        default:
            CPLError(CE_Failure, CPLE_AppDefined,
                     "Unsupported CUDA DEM mode: %d",
                     static_cast<int>(eMode));
            return CE_Failure;
    }

    params.pafInput = afInput.data();
    params.pafOutput = afOutput.data();
    params.nXSize = nXSize;
    params.nYSize = nYSize;
    params.dfCellSizeX = dfCellSizeX;
    params.dfCellSizeY = dfCellSizeY;
    params.dfAltitude = dfAltitude;
    params.dfAzimuth = dfAzimuth;
    params.dfZFactor = dfZFactor;
    params.bAngleAsAzimuth = bAngleAsAzimuth;
    params.nSlopeFormat = nSlopeFormat;
    params.fDstNoDataValue = fDstNoDataValue;

    // Call GPU kernel
    int nRet = g_pfnDEMProcess(&params);
    if (nRet != 0)
    {
        CPLError(CE_Warning, CPLE_AppDefined,
                 "CUDA DEM processing failed (error %d), falling back to CPU",
                 nRet);
        return CE_Failure;
    }

    // Write output to destination band
    if (GDALRasterIO(hDstBand, GF_Write, 0, 0, nXSize, nYSize,
                     afOutput.data(), nXSize, nYSize, GDT_Float32, 0,
                     0) != CE_None)
    {
        CPLError(CE_Failure, CPLE_AppDefined,
                 "Failed to write output for CUDA DEM processing");
        return CE_Failure;
    }

    // Report completion
    if (pfnProgress)
        pfnProgress(1.0, "", pProgressArg);

    return CE_None;
}
