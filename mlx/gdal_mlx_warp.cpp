/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  Warp resampling via MLX custom Metal kernels on Apple Silicon.
 *           Uses unified memory -- no GPU malloc/free/memcpy needed.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

/*
 * This file launches the warp resampling Metal shaders defined in
 * gdal_mlx_shaders.h through the MLX C++ API.  Because Apple Silicon
 * uses unified memory, host pointers are wrapped directly as MLX arrays
 * (zero-copy), and results are read back with a simple memcpy after
 * mx::eval().
 *
 * Supported interpolation:
 *   warp_bilinear_f32  -- bilinear
 *   warp_cubic_f32     -- cubic convolution
 *   warp_lanczos_f32   -- Lanczos windowed sinc
 *
 * Supported data types: Byte, UInt16, Int16, Float32
 * Non-float32 types are converted to float32 before the GPU kernel and
 * converted back after.
 */

#include "gdal_mlx_priv.h"
#include "gdal_mlx_shaders.h"

#include <mlx/mlx.h>
#include <cstring>
#include <cmath>
#include <vector>

namespace mx = mlx::core;

/* -------------------------------------------------------------------- */
/*                   Bytes per pixel for each type                      */
/* -------------------------------------------------------------------- */

static size_t sGetBytesPerPixel(GDALMLXDataType eDT)
{
    switch (eDT)
    {
        case GDAL_MLX_DT_BYTE:
            return 1;
        case GDAL_MLX_DT_UINT16:
        case GDAL_MLX_DT_INT16:
            return 2;
        case GDAL_MLX_DT_FLOAT32:
            return 4;
    }
    return 1;
}

/* -------------------------------------------------------------------- */
/*        Convert source band to float32 vector (for non-f32 types)     */
/* -------------------------------------------------------------------- */

static std::vector<float> sConvertToFloat32(const void *pData,
                                            GDALMLXDataType eDT,
                                            size_t nPixels)
{
    std::vector<float> result(nPixels);
    switch (eDT)
    {
        case GDAL_MLX_DT_BYTE:
        {
            const uint8_t *pSrc = static_cast<const uint8_t *>(pData);
            for (size_t i = 0; i < nPixels; i++)
                result[i] = static_cast<float>(pSrc[i]);
            break;
        }
        case GDAL_MLX_DT_UINT16:
        {
            const uint16_t *pSrc = static_cast<const uint16_t *>(pData);
            for (size_t i = 0; i < nPixels; i++)
                result[i] = static_cast<float>(pSrc[i]);
            break;
        }
        case GDAL_MLX_DT_INT16:
        {
            const int16_t *pSrc = static_cast<const int16_t *>(pData);
            for (size_t i = 0; i < nPixels; i++)
                result[i] = static_cast<float>(pSrc[i]);
            break;
        }
        case GDAL_MLX_DT_FLOAT32:
        {
            const float *pSrc = static_cast<const float *>(pData);
            for (size_t i = 0; i < nPixels; i++)
                result[i] = pSrc[i];
            break;
        }
    }
    return result;
}

/* -------------------------------------------------------------------- */
/*    Convert float32 result back to original data type and copy out    */
/* -------------------------------------------------------------------- */

static void sConvertFromFloat32(const float *pSrc, void *pDst,
                                GDALMLXDataType eDT, size_t nPixels)
{
    switch (eDT)
    {
        case GDAL_MLX_DT_BYTE:
        {
            uint8_t *pOut = static_cast<uint8_t *>(pDst);
            for (size_t i = 0; i < nPixels; i++)
            {
                float v = pSrc[i];
                if (v < 0.0f)
                    v = 0.0f;
                if (v > 255.0f)
                    v = 255.0f;
                pOut[i] = static_cast<uint8_t>(v + 0.5f);
            }
            break;
        }
        case GDAL_MLX_DT_UINT16:
        {
            uint16_t *pOut = static_cast<uint16_t *>(pDst);
            for (size_t i = 0; i < nPixels; i++)
            {
                float v = pSrc[i];
                if (v < 0.0f)
                    v = 0.0f;
                if (v > 65535.0f)
                    v = 65535.0f;
                pOut[i] = static_cast<uint16_t>(v + 0.5f);
            }
            break;
        }
        case GDAL_MLX_DT_INT16:
        {
            int16_t *pOut = static_cast<int16_t *>(pDst);
            for (size_t i = 0; i < nPixels; i++)
            {
                float v = pSrc[i];
                if (v < -32768.0f)
                    v = -32768.0f;
                if (v > 32767.0f)
                    v = 32767.0f;
                pOut[i] = static_cast<int16_t>(v + (v >= 0.0f ? 0.5f : -0.5f));
            }
            break;
        }
        case GDAL_MLX_DT_FLOAT32:
        {
            memcpy(pDst, pSrc, nPixels * sizeof(float));
            break;
        }
    }
}

/* -------------------------------------------------------------------- */
/*                  Shader / kernel name selection                       */
/* -------------------------------------------------------------------- */

static const std::string &sGetShaderSource(GDALMLXResampleAlg eAlg)
{
    switch (eAlg)
    {
        case GDAL_MLX_RESAMPLE_BILINEAR:
            return kWarpBilinearF32;
        case GDAL_MLX_RESAMPLE_CUBIC:
            return kWarpCubicF32;
        case GDAL_MLX_RESAMPLE_LANCZOS:
            return kWarpLanczosF32;
    }
    return kWarpBilinearF32;
}

static const std::string &sGetShaderHeader(GDALMLXResampleAlg eAlg)
{
    static const std::string sEmpty;
    switch (eAlg)
    {
        case GDAL_MLX_RESAMPLE_BILINEAR:
            return sEmpty;
        case GDAL_MLX_RESAMPLE_CUBIC:
            return kWarpCubicHeader;
        case GDAL_MLX_RESAMPLE_LANCZOS:
            return kWarpLanczosHeader;
    }
    return sEmpty;
}

static const char *sGetKernelName(GDALMLXResampleAlg eAlg)
{
    switch (eAlg)
    {
        case GDAL_MLX_RESAMPLE_BILINEAR:
            return "warp_bilinear_f32";
        case GDAL_MLX_RESAMPLE_CUBIC:
            return "warp_cubic_f32";
        case GDAL_MLX_RESAMPLE_LANCZOS:
            return "warp_lanczos_f32";
    }
    return "warp_bilinear_f32";
}

/* -------------------------------------------------------------------- */
/*                    GDALMLXWarpResampleImpl                            */
/* -------------------------------------------------------------------- */

int GDALMLXWarpResampleImpl(const GDALMLXWarpParams *pParams)
{
    if (!pParams || !GDALMLXIsAvailable())
        return GDAL_MLX_ERR_INVALID_PARAM;

    const int nSrcW = pParams->nSrcXSize;
    const int nSrcH = pParams->nSrcYSize;
    const int nDstW = pParams->nDstXSize;
    const int nDstH = pParams->nDstYSize;
    const int nBands = pParams->nBands;
    const size_t nSrcPixels = static_cast<size_t>(nSrcW) * nSrcH;
    const size_t nDstPixels = static_cast<size_t>(nDstW) * nDstH;
    const size_t nBPP = sGetBytesPerPixel(pParams->eDataType);

    if (nSrcPixels == 0 || nDstPixels == 0 || nBands <= 0)
        return GDAL_MLX_ERR_INVALID_PARAM;

    const std::string &shaderSource = sGetShaderSource(pParams->eResampleAlg);
    const std::string &shaderHeader = sGetShaderHeader(pParams->eResampleAlg);
    const char *pszKernelName = sGetKernelName(pParams->eResampleAlg);

    try
    {
        /* --------------------------------------------------------- */
        /*  Wrap coordinate maps as MLX arrays (zero-copy)           */
        /* --------------------------------------------------------- */
        auto mapX = mx::array(pParams->pafDstToSrcX,
                              {static_cast<int>(nDstPixels)}, mx::float32);
        auto mapY = mx::array(pParams->pafDstToSrcY,
                              {static_cast<int>(nDstPixels)}, mx::float32);
        auto success = mx::array(pParams->panSuccess,
                                 {static_cast<int>(nDstPixels)}, mx::int32);

        /* --------------------------------------------------------- */
        /*  Scalar dimension constants                               */
        /* --------------------------------------------------------- */
        auto srcW = mx::array(nSrcW);
        auto srcH = mx::array(nSrcH);
        auto dstW = mx::array(nDstW);
        auto dstH = mx::array(nDstH);

        /* --------------------------------------------------------- */
        /*  Grid and threadgroup dimensions                          */
        /* --------------------------------------------------------- */
        const int nGridX =
            (static_cast<int>(nDstPixels) + 255) / 256 * 256;

        /* --------------------------------------------------------- */
        /*  Process bands sequentially                               */
        /* --------------------------------------------------------- */
        for (int iBand = 0; iBand < nBands; iBand++)
        {
            /* ----------------------------------------------------- */
            /*  Convert source band to float32 if needed             */
            /* ----------------------------------------------------- */
            mx::array srcArray;
            if (pParams->eDataType == GDAL_MLX_DT_FLOAT32)
            {
                srcArray = mx::array(
                    static_cast<const float *>(pParams->papSrcBands[iBand]),
                    {static_cast<int>(nSrcPixels)}, mx::float32);
            }
            else
            {
                std::vector<float> srcF32 = sConvertToFloat32(
                    pParams->papSrcBands[iBand], pParams->eDataType,
                    nSrcPixels);
                srcArray = mx::array(srcF32.data(),
                                     {static_cast<int>(nSrcPixels)},
                                     mx::float32);
                // Force evaluation so the vector can be reused safely
                mx::eval(srcArray);
            }

            /* ----------------------------------------------------- */
            /*  Compile and run the Metal kernel                     */
            /* ----------------------------------------------------- */
            auto kernel = mx::fast::metal_kernel(
                pszKernelName,
                {"src", "map_x", "map_y", "success", "src_w", "src_h",
                 "dst_w", "dst_h"},
                {"out"},
                shaderSource,
                shaderHeader);

            auto result = kernel(
                {srcArray, mapX, mapY, success, srcW, srcH, dstW, dstH},
                {{static_cast<int>(nDstPixels)}},
                {nGridX, 1, 1},
                {256, 1, 1});

            mx::eval(result[0]);

            /* ----------------------------------------------------- */
            /*  Convert back and copy to destination                 */
            /* ----------------------------------------------------- */
            const float *pResult = result[0].data<float>();

            if (pParams->eDataType == GDAL_MLX_DT_FLOAT32)
            {
                memcpy(pParams->papDstBands[iBand], pResult,
                       nDstPixels * sizeof(float));
            }
            else
            {
                sConvertFromFloat32(pResult, pParams->papDstBands[iBand],
                                    pParams->eDataType, nDstPixels);
            }
        }

        /* --------------------------------------------------------- */
        /*  Set destination density for valid pixels (CPU loop)      */
        /* --------------------------------------------------------- */
        if (pParams->pafDstDensity && pParams->panSuccess)
        {
            for (size_t i = 0; i < nDstPixels; i++)
            {
                if (pParams->panSuccess[i] &&
                    pParams->pafDstDensity[i] >= 0.0f)
                    pParams->pafDstDensity[i] = 1.0f;
            }
        }
    }
    catch (const std::exception & /* e */)
    {
        return GDAL_MLX_ERR_KERNEL;
    }

    return GDAL_MLX_ERR_NONE;
}
