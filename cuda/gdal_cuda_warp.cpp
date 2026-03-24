/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  Warp resampling via NVIDIA NPP nppiRemap.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

/*
 * This file delegates warp resampling to NPP's nppiRemap(), which accepts
 * pre-computed coordinate maps and performs per-pixel interpolation on the GPU.
 *
 * Supported interpolation modes:
 *   NPPI_INTER_LINEAR   → bilinear
 *   NPPI_INTER_CUBIC    → cubic convolution (equivalent to GRA_Cubic)
 *   NPPI_INTER_LANCZOS  → Lanczos windowed sinc
 *
 * Supported data types: 8u (Byte), 16u (UInt16), 16s (Int16), 32f (Float32)
 *
 * Data flow per call:
 *   1. Allocate GPU buffers for source image, coordinate maps, destination
 *   2. Upload source image + coordinate maps (host → device)
 *   3. Call nppiRemap per band
 *   4. Download destination image (device → host)
 *   5. Free GPU buffers
 */

#include "gdal_cuda_priv.h"

#include <nppi_geometry_transforms.h>
#include <cuda_runtime.h>
#include <cstring>

/* -------------------------------------------------------------------- */
/*                   Interpolation mode mapping                         */
/* -------------------------------------------------------------------- */

static int sGetNPPInterpolation(GDALCUDAResampleAlg eAlg)
{
    switch (eAlg)
    {
        case GDAL_CUDA_RESAMPLE_BILINEAR:
            return NPPI_INTER_LINEAR;
        case GDAL_CUDA_RESAMPLE_CUBIC:
            return NPPI_INTER_CUBIC;
        case GDAL_CUDA_RESAMPLE_LANCZOS:
            return NPPI_INTER_LANCZOS;
    }
    return NPPI_INTER_LINEAR;
}

/* -------------------------------------------------------------------- */
/*                   Bytes per pixel for each type                      */
/* -------------------------------------------------------------------- */

static size_t sGetBytesPerPixel(GDALCUDADataType eDT)
{
    switch (eDT)
    {
        case GDAL_CUDA_DT_BYTE:
            return 1;
        case GDAL_CUDA_DT_UINT16:
        case GDAL_CUDA_DT_INT16:
            return 2;
        case GDAL_CUDA_DT_FLOAT32:
            return 4;
    }
    return 1;
}

/* -------------------------------------------------------------------- */
/*               NPP Remap wrapper per data type                       */
/* -------------------------------------------------------------------- */

static NppStatus sRemapBand_8u(const Npp8u *pSrc, NppiSize oSrcSize,
                               int nSrcStep, NppiRect oSrcROI,
                               const Npp32f *pXMap, int nXMapStep,
                               const Npp32f *pYMap, int nYMapStep,
                               Npp8u *pDst, int nDstStep, NppiSize oDstSize,
                               int eInterp)
{
    return nppiRemap_8u_C1R(pSrc, oSrcSize, nSrcStep, oSrcROI, pXMap,
                            nXMapStep, pYMap, nYMapStep, pDst, nDstStep,
                            oDstSize, eInterp);
}

static NppStatus sRemapBand_16u(const Npp16u *pSrc, NppiSize oSrcSize,
                                int nSrcStep, NppiRect oSrcROI,
                                const Npp32f *pXMap, int nXMapStep,
                                const Npp32f *pYMap, int nYMapStep,
                                Npp16u *pDst, int nDstStep, NppiSize oDstSize,
                                int eInterp)
{
    return nppiRemap_16u_C1R(pSrc, oSrcSize, nSrcStep, oSrcROI, pXMap,
                             nXMapStep, pYMap, nYMapStep, pDst, nDstStep,
                             oDstSize, eInterp);
}

static NppStatus sRemapBand_16s(const Npp16s *pSrc, NppiSize oSrcSize,
                                int nSrcStep, NppiRect oSrcROI,
                                const Npp32f *pXMap, int nXMapStep,
                                const Npp32f *pYMap, int nYMapStep,
                                Npp16s *pDst, int nDstStep, NppiSize oDstSize,
                                int eInterp)
{
    return nppiRemap_16s_C1R(pSrc, oSrcSize, nSrcStep, oSrcROI, pXMap,
                             nXMapStep, pYMap, nYMapStep, pDst, nDstStep,
                             oDstSize, eInterp);
}

static NppStatus sRemapBand_32f(const Npp32f *pSrc, NppiSize oSrcSize,
                                int nSrcStep, NppiRect oSrcROI,
                                const Npp32f *pXMap, int nXMapStep,
                                const Npp32f *pYMap, int nYMapStep,
                                Npp32f *pDst, int nDstStep, NppiSize oDstSize,
                                int eInterp)
{
    return nppiRemap_32f_C1R(pSrc, oSrcSize, nSrcStep, oSrcROI, pXMap,
                             nXMapStep, pYMap, nYMapStep, pDst, nDstStep,
                             oDstSize, eInterp);
}

/* -------------------------------------------------------------------- */
/*                   GDALCUDAWarpResampleImpl                           */
/* -------------------------------------------------------------------- */

int GDALCUDAWarpResampleImpl(const GDALCUDAWarpParams *pParams)
{
    if (!pParams || !GDALCUDAIsAvailable())
        return 1;

    const int nSrcW = pParams->nSrcXSize;
    const int nSrcH = pParams->nSrcYSize;
    const int nDstW = pParams->nDstXSize;
    const int nDstH = pParams->nDstYSize;
    const int nBands = pParams->nBands;
    const size_t nBPP = sGetBytesPerPixel(pParams->eDataType);
    const int eInterp = sGetNPPInterpolation(pParams->eResampleAlg);

    const size_t nSrcBandBytes = static_cast<size_t>(nSrcW) * nSrcH * nBPP;
    const size_t nDstBandBytes = static_cast<size_t>(nDstW) * nDstH * nBPP;
    const size_t nMapBytes =
        static_cast<size_t>(nDstW) * nDstH * sizeof(float);

    // NPP sizes and ROI
    NppiSize oSrcSize = {nSrcW, nSrcH};
    NppiRect oSrcROI = {0, 0, nSrcW, nSrcH};
    NppiSize oDstSize = {nDstW, nDstH};
    const int nSrcStep = nSrcW * static_cast<int>(nBPP);
    const int nDstStep = nDstW * static_cast<int>(nBPP);
    const int nMapStep = nDstW * static_cast<int>(sizeof(float));

    // Allocate GPU memory for coordinate maps (shared across bands)
    Npp32f *d_mapX = static_cast<Npp32f *>(GDALCUDAMalloc(nMapBytes));
    Npp32f *d_mapY = static_cast<Npp32f *>(GDALCUDAMalloc(nMapBytes));
    if (!d_mapX || !d_mapY)
    {
        GDALCUDAFree(d_mapX);
        GDALCUDAFree(d_mapY);
        return 2;
    }

    // Upload coordinate maps
    if (GDALCUDAMemcpyHtoD(d_mapX, pParams->pafDstToSrcX, nMapBytes) != 0 ||
        GDALCUDAMemcpyHtoD(d_mapY, pParams->pafDstToSrcY, nMapBytes) != 0)
    {
        GDALCUDAFree(d_mapX);
        GDALCUDAFree(d_mapY);
        return 3;
    }

    // Allocate GPU memory for one source and one destination band
    void *d_src = GDALCUDAMalloc(nSrcBandBytes);
    void *d_dst = GDALCUDAMalloc(nDstBandBytes);
    if (!d_src || !d_dst)
    {
        GDALCUDAFree(d_mapX);
        GDALCUDAFree(d_mapY);
        GDALCUDAFree(d_src);
        GDALCUDAFree(d_dst);
        return 2;
    }

    int nResult = 0;

    // Process each band
    for (int iBand = 0; iBand < nBands && nResult == 0; iBand++)
    {
        // Upload source band
        if (GDALCUDAMemcpyHtoD(d_src, pParams->papSrcBands[iBand],
                               nSrcBandBytes) != 0)
        {
            nResult = 3;
            break;
        }

        // Clear destination
        cudaMemset(d_dst, 0, nDstBandBytes);

        // Call NPP nppiRemap for the appropriate data type
        NppStatus eStatus = NPP_NOT_IMPLEMENTED_ERROR;

        switch (pParams->eDataType)
        {
            case GDAL_CUDA_DT_BYTE:
                eStatus = sRemapBand_8u(
                    static_cast<const Npp8u *>(d_src), oSrcSize, nSrcStep,
                    oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                    static_cast<Npp8u *>(d_dst), nDstStep, oDstSize, eInterp);
                break;
            case GDAL_CUDA_DT_UINT16:
                eStatus = sRemapBand_16u(
                    static_cast<const Npp16u *>(d_src), oSrcSize, nSrcStep,
                    oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                    static_cast<Npp16u *>(d_dst), nDstStep, oDstSize, eInterp);
                break;
            case GDAL_CUDA_DT_INT16:
                eStatus = sRemapBand_16s(
                    static_cast<const Npp16s *>(d_src), oSrcSize, nSrcStep,
                    oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                    static_cast<Npp16s *>(d_dst), nDstStep, oDstSize, eInterp);
                break;
            case GDAL_CUDA_DT_FLOAT32:
                eStatus = sRemapBand_32f(
                    static_cast<const Npp32f *>(d_src), oSrcSize, nSrcStep,
                    oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                    static_cast<Npp32f *>(d_dst), nDstStep, oDstSize, eInterp);
                break;
        }

        if (eStatus != NPP_SUCCESS)
        {
            nResult = 4;
            break;
        }

        // Download destination band
        if (GDALCUDAMemcpyDtoH(pParams->papDstBands[iBand], d_dst,
                               nDstBandBytes) != 0)
        {
            nResult = 5;
            break;
        }
    }

    // Set destination density for successfully-mapped pixels
    if (nResult == 0 && pParams->pafDstDensity)
    {
        const size_t nDstPixels = static_cast<size_t>(nDstW) * nDstH;
        for (size_t i = 0; i < nDstPixels; i++)
        {
            if (pParams->panSuccess[i])
                pParams->pafDstDensity[i] = 1.0f;
        }
    }

    // Cleanup
    GDALCUDAFree(d_src);
    GDALCUDAFree(d_dst);
    GDALCUDAFree(d_mapX);
    GDALCUDAFree(d_mapY);

    return nResult;
}
