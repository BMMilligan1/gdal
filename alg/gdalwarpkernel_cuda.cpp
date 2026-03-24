/******************************************************************************
 *
 * Project:  GDAL Warp API
 * Purpose:  CUDA GPU dispatch layer -- loads libgdal_cuda.so via CPLGetSymbol,
 *           pre-computes coordinate mappings on CPU, marshals data to/from
 *           the GPU plugin.  Pure C++ -- no CUDA headers.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdalwarpkernel_cuda.h"

#include "cpl_conv.h"
#include "cpl_error.h"
#include "cpl_multiproc.h"
#include "cpl_string.h"
#include "gdal.h"
#include "gdal_alg.h"

// The C ABI header -- no CUDA dependency
#include "../cuda/gdal_cuda_api.h"

#include <cstring>
#include <mutex>
#include <vector>

/* -------------------------------------------------------------------- */
/*                    Plugin function pointer cache                     */
/* -------------------------------------------------------------------- */

static std::mutex g_cudaPluginMutex;
static bool g_bPluginLoadAttempted = false;
static bool g_bPluginAvailable = false;
static GDALCUDAPluginInfo g_pluginInfo;

static GDALCUDAPluginProbeFn g_pfnProbe = nullptr;
static GDALCUDAWarpResampleFn g_pfnWarp = nullptr;

/* -------------------------------------------------------------------- */
/*                    LoadCUDAPlugin (internal)                         */
/* -------------------------------------------------------------------- */

static bool LoadCUDAPlugin()
{
    std::lock_guard<std::mutex> lock(g_cudaPluginMutex);

    if (g_bPluginLoadAttempted)
        return g_bPluginAvailable;
    g_bPluginLoadAttempted = true;

    // Allow override of plugin path
    const char *pszLib =
        CPLGetConfigOption("GDAL_CUDA_PLUGIN", GDAL_CUDA_PLUGIN_NAME);

    // Load probe function
    g_pfnProbe = reinterpret_cast<GDALCUDAPluginProbeFn>(
        CPLGetSymbol(pszLib, GDAL_CUDA_SYMBOL_PROBE));
    if (!g_pfnProbe)
    {
        CPLDebug("WARP_CUDA", "Cannot load %s from %s",
                 GDAL_CUDA_SYMBOL_PROBE, pszLib);
        return false;
    }

    // Probe device
    memset(&g_pluginInfo, 0, sizeof(g_pluginInfo));
    int nRet = g_pfnProbe(&g_pluginInfo);
    if (nRet != 0)
    {
        CPLDebug("WARP_CUDA", "GDALCUDAPluginProbe() returned %d", nRet);
        return false;
    }

    // ABI version check
    if (g_pluginInfo.nABIVersion != GDAL_CUDA_ABI_VERSION)
    {
        CPLError(CE_Warning, CPLE_AppDefined,
                 "CUDA plugin ABI version %d does not match expected %d",
                 g_pluginInfo.nABIVersion, GDAL_CUDA_ABI_VERSION);
        return false;
    }

    // Load warp function
    g_pfnWarp = reinterpret_cast<GDALCUDAWarpResampleFn>(
        CPLGetSymbol(pszLib, GDAL_CUDA_SYMBOL_WARP));
    if (!g_pfnWarp)
    {
        CPLDebug("WARP_CUDA", "Cannot load %s", GDAL_CUDA_SYMBOL_WARP);
        return false;
    }

    g_bPluginAvailable = true;

    CPLDebug("WARP_CUDA",
             "CUDA plugin loaded: device=%s, memory=%lu MB, compute=%d.%d",
             g_pluginInfo.szDeviceName,
             static_cast<unsigned long>(g_pluginInfo.nTotalMem / (1024 * 1024)),
             g_pluginInfo.nComputeMajor, g_pluginInfo.nComputeMinor);

    return true;
}

/* -------------------------------------------------------------------- */
/*                      Data type mapping                               */
/* -------------------------------------------------------------------- */

static bool sMapDataType(GDALDataType eDT, GDALCUDADataType &eCudaDT)
{
    switch (eDT)
    {
        case GDT_Byte:
            eCudaDT = GDAL_CUDA_DT_BYTE;
            return true;
        case GDT_UInt16:
            eCudaDT = GDAL_CUDA_DT_UINT16;
            return true;
        case GDT_Int16:
            eCudaDT = GDAL_CUDA_DT_INT16;
            return true;
        case GDT_Float32:
            eCudaDT = GDAL_CUDA_DT_FLOAT32;
            return true;
        default:
            return false;
    }
}

static bool sMapResampleAlg(GDALResampleAlg eAlg, GDALCUDAResampleAlg &eCudaAlg)
{
    switch (eAlg)
    {
        case GRA_Bilinear:
            eCudaAlg = GDAL_CUDA_RESAMPLE_BILINEAR;
            return true;
        case GRA_Cubic:
            eCudaAlg = GDAL_CUDA_RESAMPLE_CUBIC;
            return true;
        case GRA_Lanczos:
            eCudaAlg = GDAL_CUDA_RESAMPLE_LANCZOS;
            return true;
        default:
            return false;
    }
}

/* -------------------------------------------------------------------- */
/*                        GWKCUDAIsAvailable                            */
/* -------------------------------------------------------------------- */

bool GWKCUDAIsAvailable(const GDALWarpKernel *poWK)
{
    // Master switch
    if (!CPLTestBool(CPLGetConfigOption("GDAL_USE_CUDA", "NO")))
        return false;

    // Per-operation override
    const char *pszUseCUDA =
        CSLFetchNameValue(poWK->papszWarpOptions, "USE_CUDA");
    if (pszUseCUDA && !CPLTestBool(pszUseCUDA))
        return false;

    // Check data type support
    GDALCUDADataType eCudaDT;
    if (!sMapDataType(poWK->eWorkingDataType, eCudaDT))
        return false;

    // Check resample algorithm support
    GDALCUDAResampleAlg eCudaAlg;
    if (!sMapResampleAlg(poWK->eResample, eCudaAlg))
        return false;

    // Only the no-masks fast path
    if (poWK->papanBandSrcValid != nullptr ||
        poWK->panUnifiedSrcValid != nullptr ||
        poWK->pafUnifiedSrcDensity != nullptr ||
        poWK->panDstValid != nullptr)
        return false;

    // Minimum pixel threshold
    const int nMinPixels = atoi(
        CPLGetConfigOption("GDAL_CUDA_MIN_PIXELS", "65536")); // 256x256
    const int nDstPixels = poWK->nDstXSize * poWK->nDstYSize;
    if (nDstPixels < nMinPixels)
        return false;

    // Try to load the plugin
    return LoadCUDAPlugin();
}

/* -------------------------------------------------------------------- */
/*                       GWKCUDAPerformWarp                             */
/* -------------------------------------------------------------------- */

CPLErr GWKCUDAPerformWarp(GDALWarpKernel *poWK)
{
    CPLDebug("WARP_CUDA",
             "GPU warp: %dx%d src, %dx%d dst, %d bands, resample=%d",
             poWK->nSrcXSize, poWK->nSrcYSize, poWK->nDstXSize,
             poWK->nDstYSize, poWK->nBands, static_cast<int>(poWK->eResample));

    const int nDstXSize = poWK->nDstXSize;
    const int nDstYSize = poWK->nDstYSize;
    const size_t nDstPixels = static_cast<size_t>(nDstXSize) * nDstYSize;

    /* ----------------------------------------------------------------- */
    /*  Step 1: Pre-compute coordinate maps on CPU via pfnTransformer    */
    /* ----------------------------------------------------------------- */
    std::vector<float> adfMapX(nDstPixels);
    std::vector<float> adfMapY(nDstPixels);
    std::vector<int> anSuccess(nDstPixels);

    // Temporary double-precision arrays for the transformer
    std::vector<double> adfX(nDstXSize);
    std::vector<double> adfY(nDstXSize);
    std::vector<double> adfZ(nDstXSize, 0.0);
    std::vector<int> abSuccess(nDstXSize);

    for (int iDstY = 0; iDstY < nDstYSize; iDstY++)
    {
        // Fill destination coordinates for this scanline
        for (int iDstX = 0; iDstX < nDstXSize; iDstX++)
        {
            adfX[iDstX] = iDstX + 0.5 + poWK->nDstXOff;
            adfY[iDstX] = iDstY + 0.5 + poWK->nDstYOff;
            adfZ[iDstX] = 0.0;
        }

        // Transform to source coordinates
        poWK->pfnTransformer(poWK->pTransformerArg, TRUE, nDstXSize,
                             adfX.data(), adfY.data(), adfZ.data(),
                             abSuccess.data());

        // Store results in float coordinate maps (relative to source buffer)
        const size_t nRowOff = static_cast<size_t>(iDstY) * nDstXSize;
        for (int iDstX = 0; iDstX < nDstXSize; iDstX++)
        {
            if (abSuccess[iDstX])
            {
                const double dfSrcX = adfX[iDstX] - poWK->nSrcXOff;
                const double dfSrcY = adfY[iDstX] - poWK->nSrcYOff;

                // Bounds check
                if (dfSrcX >= 0 && dfSrcX < poWK->nSrcXSize && dfSrcY >= 0 &&
                    dfSrcY < poWK->nSrcYSize)
                {
                    adfMapX[nRowOff + iDstX] = static_cast<float>(dfSrcX);
                    adfMapY[nRowOff + iDstX] = static_cast<float>(dfSrcY);
                    anSuccess[nRowOff + iDstX] = 1;
                }
                else
                {
                    adfMapX[nRowOff + iDstX] = -1.0f;
                    adfMapY[nRowOff + iDstX] = -1.0f;
                    anSuccess[nRowOff + iDstX] = 0;
                }
            }
            else
            {
                adfMapX[nRowOff + iDstX] = -1.0f;
                adfMapY[nRowOff + iDstX] = -1.0f;
                anSuccess[nRowOff + iDstX] = 0;
            }
        }
    }

    /* ----------------------------------------------------------------- */
    /*  Step 2: Marshal parameters for the GPU plugin                    */
    /* ----------------------------------------------------------------- */
    GDALCUDAWarpParams params;
    memset(&params, 0, sizeof(params));

    GDALCUDAResampleAlg eCudaAlg;
    GDALCUDADataType eCudaDT;
    sMapResampleAlg(poWK->eResample, eCudaAlg);
    sMapDataType(poWK->eWorkingDataType, eCudaDT);

    params.eResampleAlg = eCudaAlg;
    params.eDataType = eCudaDT;
    params.nBands = poWK->nBands;
    params.nSrcXSize = poWK->nSrcXSize;
    params.nSrcYSize = poWK->nSrcYSize;
    params.papSrcBands =
        const_cast<const void *const *>(
            reinterpret_cast<void **>(poWK->papabySrcImage));
    params.nDstXSize = nDstXSize;
    params.nDstYSize = nDstYSize;
    params.papDstBands =
        reinterpret_cast<void *const *>(poWK->papabyDstImage);
    params.pafDstToSrcX = adfMapX.data();
    params.pafDstToSrcY = adfMapY.data();
    params.panSuccess = anSuccess.data();
    params.pafDstDensity = poWK->pafDstDensity;

    /* ----------------------------------------------------------------- */
    /*  Step 3: Call the GPU plugin                                      */
    /* ----------------------------------------------------------------- */
    int nRet = g_pfnWarp(&params);
    if (nRet != 0)
    {
        CPLError(CE_Warning, CPLE_AppDefined,
                 "CUDA warp failed (error %d), falling back to CPU", nRet);
        return CE_Failure;
    }

    /* ----------------------------------------------------------------- */
    /*  Step 4: Report progress (per-chunk, not per-scanline)            */
    /* ----------------------------------------------------------------- */
    if (!poWK->pfnProgress(poWK->dfProgressBase + poWK->dfProgressScale, "",
                           poWK->pProgress))
    {
        CPLError(CE_Failure, CPLE_UserInterrupt, "User terminated");
        return CE_Failure;
    }

    return CE_None;
}
