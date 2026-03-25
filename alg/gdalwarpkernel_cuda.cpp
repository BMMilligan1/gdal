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

#include <cmath>
#include <cstring>
#include <mutex>
#include <new>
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
    const int64_t nDstPixels =
        static_cast<int64_t>(poWK->nDstXSize) * poWK->nDstYSize;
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
    if (!g_pfnWarp)
    {
        CPLError(CE_Failure, CPLE_AppDefined,
                 "CUDA warp function not loaded");
        return CE_Failure;
    }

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
    std::vector<float> adfMapX;
    std::vector<float> adfMapY;
    std::vector<int> anSuccess;
    std::vector<double> adfX;
    std::vector<double> adfY;
    std::vector<double> adfZ;
    std::vector<int> abSuccess;

    try
    {
        adfMapX.resize(nDstPixels);
        adfMapY.resize(nDstPixels);
        anSuccess.resize(nDstPixels);
        adfX.resize(nDstXSize);
        adfY.resize(nDstXSize);
        adfZ.resize(nDstXSize, 0.0);
        abSuccess.resize(nDstXSize);
    }
    catch (const std::bad_alloc &)
    {
        CPLError(CE_Warning, CPLE_OutOfMemory,
                 "Cannot allocate coordinate maps for CUDA warp");
        return CE_Failure;
    }

    // SRC_COORD_PRECISION support (matching CPU path)
    const double dfSrcCoordPrecision = CPLAtof(CSLFetchNameValueDef(
        poWK->papszWarpOptions, "SRC_COORD_PRECISION", "0"));
    const double dfErrorThreshold = CPLAtof(CSLFetchNameValueDef(
        poWK->papszWarpOptions, "ERROR_THRESHOLD", "0"));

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

        // Apply SRC_COORD_PRECISION rounding if configured (matching CPU path)
        if (dfSrcCoordPrecision > 0.0)
        {
            double dfPct = 0.8;
            if (dfErrorThreshold > 0 &&
                dfSrcCoordPrecision / dfErrorThreshold >= 10.0)
            {
                dfPct =
                    1.0 - 2 * 1.0 / (dfSrcCoordPrecision / dfErrorThreshold);
            }
            const double dfExactTransformThreshold =
                0.5 * dfPct * dfSrcCoordPrecision;

            for (int iDstX = 0; iDstX < nDstXSize; iDstX++)
            {
                if (!abSuccess[iDstX])
                    continue;
                const double dfXRounded =
                    floor(adfX[iDstX] / dfSrcCoordPrecision + 0.5) *
                    dfSrcCoordPrecision;
                const double dfYRounded =
                    floor(adfY[iDstX] / dfSrcCoordPrecision + 0.5) *
                    dfSrcCoordPrecision;
                if (fabs(dfXRounded - adfX[iDstX]) >
                        dfExactTransformThreshold ||
                    fabs(dfYRounded - adfY[iDstX]) >
                        dfExactTransformThreshold)
                {
                    // Re-transform this single pixel for precision
                    double dfExactX = iDstX + 0.5 + poWK->nDstXOff;
                    double dfExactY = iDstY + 0.5 + poWK->nDstYOff;
                    double dfExactZ = 0.0;
                    int nExactSuccess = 0;
                    poWK->pfnTransformer(poWK->pTransformerArg, TRUE, 1,
                                         &dfExactX, &dfExactY, &dfExactZ,
                                         &nExactSuccess);
                    if (nExactSuccess)
                    {
                        adfX[iDstX] =
                            floor(dfExactX / dfSrcCoordPrecision + 0.5) *
                            dfSrcCoordPrecision;
                        adfY[iDstX] =
                            floor(dfExactY / dfSrcCoordPrecision + 0.5) *
                            dfSrcCoordPrecision;
                    }
                }
                else
                {
                    adfX[iDstX] = dfXRounded;
                    adfY[iDstX] = dfYRounded;
                }
            }
        }

        // Store results in float32 coordinate maps (relative to source buffer).
        //
        // NOTE: Coordinate precision limitation.  Source coordinates are
        // computed in double precision on CPU, then truncated to float32 for
        // the GPU coordinate maps.  For large-offset coordinate systems
        // (e.g., UTM easting ~500000), float32 provides only ~0.03m precision.
        // The SRC_COORD_PRECISION rounding above mitigates this partially, but
        // sub-pixel accuracy is fundamentally limited by float32 mantissa bits.
        // For high-precision warps with large coordinate offsets, the CPU path
        // should be preferred.
        const size_t nRowOff = static_cast<size_t>(iDstY) * nDstXSize;
        for (int iDstX = 0; iDstX < nDstXSize; iDstX++)
        {
            if (!abSuccess[iDstX] || std::isnan(adfX[iDstX]) ||
                std::isnan(adfY[iDstX]))
            {
                adfMapX[nRowOff + iDstX] = -1.0f;
                adfMapY[nRowOff + iDstX] = -1.0f;
                anSuccess[nRowOff + iDstX] = 0;
                continue;
            }

            double dfSrcX = adfX[iDstX] - poWK->nSrcXOff;
            double dfSrcY = adfY[iDstX] - poWK->nSrcYOff;

            // Retry single-pixel transform for near-boundary coordinates
            // (within 1 pixel), matching CPU GWKCheckAndComputeSrcOffsets
            if (dfSrcX < 0 || dfSrcX + 1e-10 >= poWK->nSrcXSize ||
                dfSrcY < 0 || dfSrcY + 1e-10 >= poWK->nSrcYSize)
            {
                if (dfSrcX >= -1 && dfSrcX < poWK->nSrcXSize + 1 &&
                    dfSrcY >= -1 && dfSrcY < poWK->nSrcYSize + 1)
                {
                    double dfRetryX = iDstX + 0.5 + poWK->nDstXOff;
                    double dfRetryY = iDstY + 0.5 + poWK->nDstYOff;
                    double dfRetryZ = 0;
                    int nRetrySuccess = 0;
                    poWK->pfnTransformer(poWK->pTransformerArg, TRUE, 1,
                                         &dfRetryX, &dfRetryY, &dfRetryZ,
                                         &nRetrySuccess);
                    if (nRetrySuccess)
                    {
                        dfSrcX = dfRetryX - poWK->nSrcXOff;
                        dfSrcY = dfRetryY - poWK->nSrcYOff;
                    }
                }
            }

            // Final bounds check with guard band
            if (dfSrcX >= -1e-10 &&
                dfSrcX + 1e-10 < poWK->nSrcXSize &&
                dfSrcY >= -1e-10 &&
                dfSrcY + 1e-10 < poWK->nSrcYSize)
            {
                dfSrcX = std::max(0.0, std::min(dfSrcX,
                    static_cast<double>(poWK->nSrcXSize) - 1e-10));
                dfSrcY = std::max(0.0, std::min(dfSrcY,
                    static_cast<double>(poWK->nSrcYSize) - 1e-10));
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
    /*  Step 3: Call the GPU plugin in chunks for progress reporting      */
    /* ----------------------------------------------------------------- */

    // For large images, split into horizontal chunks so that progress
    // callbacks fire between chunks instead of jumping 0% -> 100%.
    // Chunk height of 512 scanlines is a good balance between GPU
    // efficiency and progress granularity.
    const int nChunkHeight = std::max(
        1,
        std::min(nDstYSize,
                 atoi(CPLGetConfigOption("GDAL_CUDA_CHUNK_HEIGHT", "512"))));

    const int nChunks = (nDstYSize + nChunkHeight - 1) / nChunkHeight;

    for (int iChunk = 0; iChunk < nChunks; iChunk++)
    {
        const int nChunkY0 = iChunk * nChunkHeight;
        const int nThisChunkH =
            std::min(nChunkHeight, nDstYSize - nChunkY0);
        const size_t nChunkOff =
            static_cast<size_t>(nChunkY0) * nDstXSize;

        // Build per-chunk params pointing into the full arrays
        GDALCUDAWarpParams chunkParams = params;
        chunkParams.nDstYSize = nThisChunkH;
        chunkParams.pafDstToSrcX = adfMapX.data() + nChunkOff;
        chunkParams.pafDstToSrcY = adfMapY.data() + nChunkOff;
        chunkParams.panSuccess = anSuccess.data() + nChunkOff;

        // Build per-chunk destination band pointers
        const size_t nBPP = GDALGetDataTypeSizeBytes(poWK->eWorkingDataType);
        std::vector<void *> aChunkDstBands(poWK->nBands);
        for (int iBand = 0; iBand < poWK->nBands; iBand++)
        {
            aChunkDstBands[iBand] =
                static_cast<GByte *>(
                    reinterpret_cast<void *>(poWK->papabyDstImage[iBand])) +
                nChunkOff * nBPP;
        }
        chunkParams.papDstBands =
            reinterpret_cast<void *const *>(aChunkDstBands.data());

        if (chunkParams.pafDstDensity)
            chunkParams.pafDstDensity = poWK->pafDstDensity + nChunkOff;

        int nRet = g_pfnWarp(&chunkParams);
        if (nRet != 0)
        {
            CPLError(CE_Warning, CPLE_AppDefined,
                     "CUDA warp failed (error %d) on chunk %d/%d, "
                     "falling back to CPU",
                     nRet, iChunk + 1, nChunks);
            return CE_Failure;
        }

        // Report per-chunk progress
        const double dfChunkProgress =
            static_cast<double>(iChunk + 1) / nChunks;
        if (!poWK->pfnProgress(
                poWK->dfProgressBase +
                    poWK->dfProgressScale * dfChunkProgress,
                "", poWK->pProgress))
        {
            CPLError(CE_Failure, CPLE_UserInterrupt, "User terminated");
            return CE_Failure;
        }
    }

    return CE_None;
}
