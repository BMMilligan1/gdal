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
 *   1. Create a per-call CUDA stream for thread safety
 *   2. Allocate GPU buffers for source image, coordinate maps, destination
 *   3. Upload source image + coordinate maps (host → device, async)
 *   4. Call nppiRemap per band (or multi-channel for 3/4-band 8u)
 *   5. Download destination image (device → host, async)
 *   6. Synchronize stream and free GPU buffers
 */

#include "gdal_cuda_priv.h"

#include <nppi_geometry_transforms.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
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
/*               NPP Remap wrappers per data type (C1)                 */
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
/*          NPP Remap wrappers for multi-channel 8u (C3/C4)            */
/* -------------------------------------------------------------------- */

static NppStatus sRemapBand_8u_C3(const Npp8u *pSrc, NppiSize oSrcSize,
                                   int nSrcStep, NppiRect oSrcROI,
                                   const Npp32f *pXMap, int nXMapStep,
                                   const Npp32f *pYMap, int nYMapStep,
                                   Npp8u *pDst, int nDstStep,
                                   NppiSize oDstSize, int eInterp)
{
    return nppiRemap_8u_C3R(pSrc, oSrcSize, nSrcStep, oSrcROI, pXMap,
                            nXMapStep, pYMap, nYMapStep, pDst, nDstStep,
                            oDstSize, eInterp);
}

static NppStatus sRemapBand_8u_C4(const Npp8u *pSrc, NppiSize oSrcSize,
                                   int nSrcStep, NppiRect oSrcROI,
                                   const Npp32f *pXMap, int nXMapStep,
                                   const Npp32f *pYMap, int nYMapStep,
                                   Npp8u *pDst, int nDstStep,
                                   NppiSize oDstSize, int eInterp)
{
    return nppiRemap_8u_C4R(pSrc, oSrcSize, nSrcStep, oSrcROI, pXMap,
                            nXMapStep, pYMap, nYMapStep, pDst, nDstStep,
                            oDstSize, eInterp);
}

/* -------------------------------------------------------------------- */
/*  Multi-channel interleave/deinterleave helpers for 8u C3/C4 path    */
/* -------------------------------------------------------------------- */

static void sInterleave8u(const void *const *papBands, int nBands,
                          size_t nPixels, Npp8u *pInterleaved)
{
    for (size_t i = 0; i < nPixels; i++)
    {
        for (int b = 0; b < nBands; b++)
        {
            pInterleaved[i * nBands + b] =
                static_cast<const Npp8u *>(papBands[b])[i];
        }
    }
}

static void sDeinterleave8u(const Npp8u *pInterleaved, int nBands,
                            size_t nPixels, void *const *papBands)
{
    for (size_t i = 0; i < nPixels; i++)
    {
        for (int b = 0; b < nBands; b++)
        {
            static_cast<Npp8u *>(papBands[b])[i] =
                pInterleaved[i * nBands + b];
        }
    }
}

/* -------------------------------------------------------------------- */
/*                   GDALCUDAWarpResampleImpl                           */
/* -------------------------------------------------------------------- */

int GDALCUDAWarpResampleImpl(const GDALCUDAWarpParams *pParams)
{
    if (!pParams || !GDALCUDAIsAvailable())
        return GDAL_CUDA_ERR_INVALID_PARAM;

    const int nSrcW = pParams->nSrcXSize;
    const int nSrcH = pParams->nSrcYSize;
    const int nDstW = pParams->nDstXSize;
    const int nDstH = pParams->nDstYSize;
    const int nBands = pParams->nBands;
    const size_t nBPP = sGetBytesPerPixel(pParams->eDataType);
    const int eInterp = sGetNPPInterpolation(pParams->eResampleAlg);

    const size_t nSrcPixels = static_cast<size_t>(nSrcW) * nSrcH;
    const size_t nDstPixels = static_cast<size_t>(nDstW) * nDstH;
    const size_t nSrcBandBytes = nSrcPixels * nBPP;
    const size_t nDstBandBytes = nDstPixels * nBPP;
    const size_t nMapBytes = nDstPixels * sizeof(float);

    // NPP sizes and ROI
    NppiSize oSrcSize = {nSrcW, nSrcH};
    NppiRect oSrcROI = {0, 0, nSrcW, nSrcH};
    NppiSize oDstSize = {nDstW, nDstH};
    const int nSrcStep = nSrcW * static_cast<int>(nBPP);
    const int nDstStep = nDstW * static_cast<int>(nBPP);
    const int nMapStep = nDstW * static_cast<int>(sizeof(float));

    // Use multi-channel NPP path for 3 or 4 band Byte data
    const bool bUseMultiChannel =
        (pParams->eDataType == GDAL_CUDA_DT_BYTE) &&
        (nBands == 3 || nBands == 4);

    /* ----------------------------------------------------------------- */
    /*  Create per-call stream for thread safety                         */
    /* ----------------------------------------------------------------- */
    void *hStream = GDALCUDAStreamCreate();
    // If stream creation fails, fall back to default (synchronous) stream.
    // This is safe but loses thread isolation.
    if (!hStream)
    {
        fprintf(stderr,
                "GDAL CUDA warp: cudaStreamCreate failed, using default "
                "stream (thread isolation lost)\n");
    }

    /* ----------------------------------------------------------------- */
    /*  GPU resource declarations (all initialized to NULL for cleanup)   */
    /* ----------------------------------------------------------------- */
    Npp32f *d_mapX = nullptr;
    Npp32f *d_mapY = nullptr;
    void *d_src = nullptr;
    void *d_dst = nullptr;
    Npp8u *h_interleaved_src = nullptr;
    Npp8u *h_interleaved_dst = nullptr;

    int nResult = GDAL_CUDA_ERR_NONE;

    /* ----------------------------------------------------------------- */
    /*  Allocate coordinate maps                                         */
    /* ----------------------------------------------------------------- */
    d_mapX = static_cast<Npp32f *>(GDALCUDAMalloc(nMapBytes));
    d_mapY = static_cast<Npp32f *>(GDALCUDAMalloc(nMapBytes));
    if (!d_mapX || !d_mapY)
    {
        nResult = GDAL_CUDA_ERR_ALLOC;
        goto cleanup;
    }

    // Upload coordinate maps (async if stream available)
    if (hStream)
    {
        if (GDALCUDAMemcpyHtoDAsync(d_mapX, pParams->pafDstToSrcX, nMapBytes,
                                     hStream) != 0 ||
            GDALCUDAMemcpyHtoDAsync(d_mapY, pParams->pafDstToSrcY, nMapBytes,
                                     hStream) != 0)
        {
            nResult = GDAL_CUDA_ERR_MEMCPY;
            goto cleanup;
        }
    }
    else
    {
        if (GDALCUDAMemcpyHtoD(d_mapX, pParams->pafDstToSrcX, nMapBytes) !=
                0 ||
            GDALCUDAMemcpyHtoD(d_mapY, pParams->pafDstToSrcY, nMapBytes) != 0)
        {
            nResult = GDAL_CUDA_ERR_MEMCPY;
            goto cleanup;
        }
    }

    /* ----------------------------------------------------------------- */
    /*  Multi-channel path: 3 or 4 band Byte via C3R/C4R                */
    /* ----------------------------------------------------------------- */
    if (bUseMultiChannel)
    {
        const size_t nSrcInterleavedBytes = nSrcPixels * nBands;
        const size_t nDstInterleavedBytes = nDstPixels * nBands;
        const int nSrcStepMC = nSrcW * nBands;
        const int nDstStepMC = nDstW * nBands;

        // Allocate host interleave buffers
        h_interleaved_src =
            static_cast<Npp8u *>(malloc(nSrcInterleavedBytes));
        h_interleaved_dst =
            static_cast<Npp8u *>(malloc(nDstInterleavedBytes));
        if (!h_interleaved_src || !h_interleaved_dst)
        {
            nResult = GDAL_CUDA_ERR_ALLOC;
            goto cleanup;
        }

        // Interleave source bands on CPU
        sInterleave8u(pParams->papSrcBands, nBands, nSrcPixels,
                      h_interleaved_src);

        // Allocate GPU buffers for interleaved data
        d_src = GDALCUDAMalloc(nSrcInterleavedBytes);
        d_dst = GDALCUDAMalloc(nDstInterleavedBytes);
        if (!d_src || !d_dst)
        {
            nResult = GDAL_CUDA_ERR_ALLOC;
            goto cleanup;
        }

        // Upload interleaved source
        if (GDALCUDAMemcpyHtoD(d_src, h_interleaved_src,
                               nSrcInterleavedBytes) != 0)
        {
            nResult = GDAL_CUDA_ERR_MEMCPY;
            goto cleanup;
        }

        // Clear destination
        if (cudaMemset(d_dst, 0, nDstInterleavedBytes) != cudaSuccess)
        {
            nResult = GDAL_CUDA_ERR_MEMCPY;
            goto cleanup;
        }

        // Sync stream before NPP call (maps must be uploaded)
        if (hStream)
            GDALCUDAStreamSynchronize(hStream);

        // Single NPP call for all channels
        NppStatus eStatus;
        if (nBands == 3)
        {
            eStatus = sRemapBand_8u_C3(
                static_cast<const Npp8u *>(d_src), oSrcSize, nSrcStepMC,
                oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                static_cast<Npp8u *>(d_dst), nDstStepMC, oDstSize, eInterp);
        }
        else
        {
            eStatus = sRemapBand_8u_C4(
                static_cast<const Npp8u *>(d_src), oSrcSize, nSrcStepMC,
                oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                static_cast<Npp8u *>(d_dst), nDstStepMC, oDstSize, eInterp);
        }

        if (eStatus != NPP_SUCCESS)
        {
            nResult = GDAL_CUDA_ERR_KERNEL;
            goto cleanup;
        }

        // Download interleaved result
        if (GDALCUDAMemcpyDtoH(h_interleaved_dst, d_dst,
                               nDstInterleavedBytes) != 0)
        {
            nResult = GDAL_CUDA_ERR_DOWNLOAD;
            goto cleanup;
        }

        // Deinterleave into separate band buffers
        sDeinterleave8u(h_interleaved_dst, nBands, nDstPixels,
                        pParams->papDstBands);
    }
    else
    {
        /* ------------------------------------------------------------- */
        /*  Single-channel path: process bands sequentially with stream  */
        /* ------------------------------------------------------------- */

        // Allocate GPU memory for one source and one destination band
        d_src = GDALCUDAMalloc(nSrcBandBytes);
        d_dst = GDALCUDAMalloc(nDstBandBytes);
        if (!d_src || !d_dst)
        {
            nResult = GDAL_CUDA_ERR_ALLOC;
            goto cleanup;
        }

        // Sync stream to ensure map uploads are complete before NPP calls
        if (hStream)
            GDALCUDAStreamSynchronize(hStream);

        for (int iBand = 0; iBand < nBands; iBand++)
        {
            // Upload source band
            if (GDALCUDAMemcpyHtoD(d_src, pParams->papSrcBands[iBand],
                                   nSrcBandBytes) != 0)
            {
                nResult = GDAL_CUDA_ERR_MEMCPY;
                goto cleanup;
            }

            // Clear destination
            if (cudaMemset(d_dst, 0, nDstBandBytes) != cudaSuccess)
            {
                nResult = GDAL_CUDA_ERR_MEMCPY;
                goto cleanup;
            }

            // Call NPP nppiRemap for the appropriate data type
            NppStatus eStatus = NPP_NOT_IMPLEMENTED_ERROR;

            switch (pParams->eDataType)
            {
                case GDAL_CUDA_DT_BYTE:
                    eStatus = sRemapBand_8u(
                        static_cast<const Npp8u *>(d_src), oSrcSize, nSrcStep,
                        oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                        static_cast<Npp8u *>(d_dst), nDstStep, oDstSize,
                        eInterp);
                    break;
                case GDAL_CUDA_DT_UINT16:
                    eStatus = sRemapBand_16u(
                        static_cast<const Npp16u *>(d_src), oSrcSize, nSrcStep,
                        oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                        static_cast<Npp16u *>(d_dst), nDstStep, oDstSize,
                        eInterp);
                    break;
                case GDAL_CUDA_DT_INT16:
                    eStatus = sRemapBand_16s(
                        static_cast<const Npp16s *>(d_src), oSrcSize, nSrcStep,
                        oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                        static_cast<Npp16s *>(d_dst), nDstStep, oDstSize,
                        eInterp);
                    break;
                case GDAL_CUDA_DT_FLOAT32:
                    eStatus = sRemapBand_32f(
                        static_cast<const Npp32f *>(d_src), oSrcSize, nSrcStep,
                        oSrcROI, d_mapX, nMapStep, d_mapY, nMapStep,
                        static_cast<Npp32f *>(d_dst), nDstStep, oDstSize,
                        eInterp);
                    break;
            }

            if (eStatus != NPP_SUCCESS)
            {
                nResult = GDAL_CUDA_ERR_KERNEL;
                goto cleanup;
            }

            // Download destination band
            if (GDALCUDAMemcpyDtoH(pParams->papDstBands[iBand], d_dst,
                                   nDstBandBytes) != 0)
            {
                nResult = GDAL_CUDA_ERR_DOWNLOAD;
                goto cleanup;
            }
        }
    }

    // Set destination density for successfully-mapped pixels
    if (nResult == GDAL_CUDA_ERR_NONE && pParams->pafDstDensity &&
        pParams->panSuccess)
    {
        for (size_t i = 0; i < nDstPixels; i++)
        {
            if (pParams->panSuccess[i] && pParams->pafDstDensity[i] >= 0.0f)
                pParams->pafDstDensity[i] = 1.0f;
        }
    }

cleanup:
    GDALCUDAFree(d_src);
    GDALCUDAFree(d_dst);
    GDALCUDAFree(d_mapX);
    GDALCUDAFree(d_mapY);
    free(h_interleaved_src);
    free(h_interleaved_dst);
    GDALCUDAStreamDestroy(hStream);

    return nResult;
}
