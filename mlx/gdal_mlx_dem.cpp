/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  DEM processing (hillshade, slope, aspect) via MLX custom Metal
 *           kernels on Apple Silicon.
 *           Uses unified memory -- no GPU malloc/free/memcpy needed.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

/*
 * This file launches the DEM stencil Metal shaders defined in
 * gdal_mlx_shaders.h through the MLX C++ API.
 *
 * Mirrors the CPU implementation in apps/gdaldem_lib.cpp
 * (GDALGeneric3x3Processing / GDALHillshadeAlg / etc.)
 *
 * Each kernel implements a 3x3 stencil using Horn's method.
 * 2D grid dispatch: ceil(W/16)*16 x ceil(H/16)*16 with 16x16 threadgroups.
 *
 * Supported modes:
 *   dem_hillshade  -- combined illumination model
 *   dem_slope      -- terrain slope (degrees or percent)
 *   dem_aspect     -- terrain aspect (math or azimuth convention)
 */

#include "gdal_mlx_priv.h"
#include "gdal_mlx_shaders.h"

#include <mlx/mlx.h>
#include <cstring>
#include <cmath>

namespace mx = mlx::core;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DEG2RAD static_cast<float>(M_PI / 180.0)

/* -------------------------------------------------------------------- */
/*              Shader / kernel name selection by mode                   */
/* -------------------------------------------------------------------- */

static const std::string &sGetShaderSource(GDALMLXDEMMode eMode)
{
    switch (eMode)
    {
        case GDAL_MLX_DEM_HILLSHADE:
            return kDEMHillshade;
        case GDAL_MLX_DEM_SLOPE:
            return kDEMSlope;
        case GDAL_MLX_DEM_ASPECT:
            return kDEMAspect;
    }
    return kDEMHillshade;
}

static const char *sGetKernelName(GDALMLXDEMMode eMode)
{
    switch (eMode)
    {
        case GDAL_MLX_DEM_HILLSHADE:
            return "dem_hillshade";
        case GDAL_MLX_DEM_SLOPE:
            return "dem_slope";
        case GDAL_MLX_DEM_ASPECT:
            return "dem_aspect";
    }
    return "dem_hillshade";
}

/* -------------------------------------------------------------------- */
/*                     GDALMLXDEMProcessImpl                             */
/* -------------------------------------------------------------------- */

int GDALMLXDEMProcessImpl(const GDALMLXDEMParams *pParams)
{
    if (!pParams || !GDALMLXIsAvailable())
        return GDAL_MLX_ERR_INVALID_PARAM;

    const int nXSize = pParams->nXSize;
    const int nYSize = pParams->nYSize;

    if (nXSize < 3 || nYSize < 3)
        return GDAL_MLX_ERR_INVALID_PARAM; // Too small for 3x3 stencil

    const size_t nPixels = static_cast<size_t>(nXSize) * nYSize;

    const std::string &shaderSource = sGetShaderSource(pParams->eMode);
    const char *pszKernelName = sGetKernelName(pParams->eMode);

    try
    {
        /* --------------------------------------------------------- */
        /*  Wrap input elevation data as MLX array (zero-copy)       */
        /*  Flatten to 1D for the kernel dispatch                    */
        /* --------------------------------------------------------- */
        auto input = mx::array(pParams->pafInput,
                               {static_cast<int>(nPixels)}, mx::float32);

        /* --------------------------------------------------------- */
        /*  Scalar constants for all modes                           */
        /* --------------------------------------------------------- */
        auto xSize = mx::array(nXSize);
        auto ySize = mx::array(nYSize);
        auto cellSizeX = mx::array(static_cast<float>(pParams->dfCellSizeX));
        auto cellSizeY = mx::array(static_cast<float>(pParams->dfCellSizeY));
        auto zFactor = mx::array(static_cast<float>(pParams->dfZFactor));

        /* --------------------------------------------------------- */
        /*  2D grid dispatch: ceil(W/16)*16 x ceil(H/16)*16          */
        /* --------------------------------------------------------- */
        const int nGridDimX = ((nXSize + 15) / 16) * 16;
        const int nGridDimY = ((nYSize + 15) / 16) * 16;

        /* --------------------------------------------------------- */
        /*  Output shape: flattened to nYSize * nXSize                */
        /* --------------------------------------------------------- */
        const int nOutSize = static_cast<int>(nPixels);

        /* --------------------------------------------------------- */
        /*  Mode-specific kernel dispatch                            */
        /* --------------------------------------------------------- */
        switch (pParams->eMode)
        {
            case GDAL_MLX_DEM_HILLSHADE:
            {
                /* Pre-compute trig values on CPU (same as CUDA) */
                const float fAltRad =
                    static_cast<float>(pParams->dfAltitude) * DEG2RAD;
                const float fAzRad =
                    static_cast<float>(pParams->dfAzimuth) * DEG2RAD;
                const float fSinAlt = sinf(fAltRad);
                const float fCosAltTimesAzRadX =
                    cosf(fAltRad) * sinf(fAzRad);
                const float fCosAltTimesAzRadY =
                    cosf(fAltRad) * cosf(fAzRad);

                auto sinAlt = mx::array(fSinAlt);
                auto cosAltAzX = mx::array(fCosAltTimesAzRadX);
                auto cosAltAzY = mx::array(fCosAltTimesAzRadY);

                auto kernel = mx::fast::metal_kernel(
                    pszKernelName,
                    {"src", "width", "height", "cell_x", "cell_y",
                     "z_factor", "sin_alt", "cos_alt_az_x", "cos_alt_az_y"},
                    {"out"},
                    shaderSource);

                auto result = kernel(
                    {input, xSize, ySize, cellSizeX, cellSizeY, zFactor,
                     sinAlt, cosAltAzX, cosAltAzY},
                    {{nOutSize}},
                    {nGridDimX, nGridDimY, 1},
                    {16, 16, 1});

                mx::eval(result[0]);

                const float *pResult = result[0].data<float>();
                memcpy(pParams->pafOutput, pResult, nPixels * sizeof(float));
                break;
            }

            case GDAL_MLX_DEM_SLOPE:
            {
                auto slopeFormat = mx::array(pParams->nSlopeFormat);

                auto kernel = mx::fast::metal_kernel(
                    pszKernelName,
                    {"src", "width", "height", "cell_x", "cell_y",
                     "slope_format"},
                    {"out"},
                    shaderSource);

                auto result = kernel(
                    {input, xSize, ySize, cellSizeX, cellSizeY, slopeFormat},
                    {{nOutSize}},
                    {nGridDimX, nGridDimY, 1},
                    {16, 16, 1});

                mx::eval(result[0]);

                const float *pResult = result[0].data<float>();
                memcpy(pParams->pafOutput, pResult, nPixels * sizeof(float));
                break;
            }

            case GDAL_MLX_DEM_ASPECT:
            {
                auto angleAsAzimuth = mx::array(pParams->bAngleAsAzimuth);
                auto dstNoData = mx::array(pParams->fDstNoDataValue);

                auto kernel = mx::fast::metal_kernel(
                    pszKernelName,
                    {"src", "width", "height", "angle_as_azimuth",
                     "nodata"},
                    {"out"},
                    shaderSource);

                auto result = kernel(
                    {input, xSize, ySize, angleAsAzimuth, dstNoData},
                    {{nOutSize}},
                    {nGridDimX, nGridDimY, 1},
                    {16, 16, 1});

                mx::eval(result[0]);

                const float *pResult = result[0].data<float>();
                memcpy(pParams->pafOutput, pResult, nPixels * sizeof(float));
                break;
            }

            default:
                return GDAL_MLX_ERR_INVALID_PARAM;
        }
    }
    catch (const std::exception & /* e */)
    {
        return GDAL_MLX_ERR_KERNEL;
    }

    return GDAL_MLX_ERR_NONE;
}
