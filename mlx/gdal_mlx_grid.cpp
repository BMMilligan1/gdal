/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  IDW (Inverse Distance Weighted) grid interpolation via MLX
 *           custom Metal kernel on Apple Silicon.
 *           Uses unified memory -- no GPU malloc/free/memcpy needed.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

/*
 * This file launches the grid_idw Metal shader defined in
 * gdal_mlx_shaders.h through the MLX C++ API.
 *
 * Algorithm:  IDW with configurable power, no search radius limit.
 * Mirrors:    GDALGridInverseDistanceToAPower() in alg/gdalgrid.cpp
 *
 * One GPU thread per output grid node.  Source point coordinates are
 * converted from double to float32 on the CPU, then wrapped as MLX
 * arrays for zero-copy GPU access via unified memory.
 */

#include "gdal_mlx_priv.h"
#include "gdal_mlx_shaders.h"

#include <mlx/mlx.h>
#include <cstring>
#include <vector>

namespace mx = mlx::core;

/* -------------------------------------------------------------------- */
/*                     GDALMLXGridIDWImpl                                */
/* -------------------------------------------------------------------- */

int GDALMLXGridIDWImpl(const GDALMLXGridIDWParams *pParams)
{
    if (!pParams || !GDALMLXIsAvailable())
        return GDAL_MLX_ERR_INVALID_PARAM;

    const uint32_t nPoints = pParams->nPoints;
    const int nGridW = pParams->nGridXSize;
    const int nGridH = pParams->nGridYSize;
    const int nTotal = nGridW * nGridH;

    if (nTotal == 0 || nPoints == 0)
        return GDAL_MLX_ERR_NONE;

    try
    {
        /* --------------------------------------------------------- */
        /*  Convert source points from double to float32             */
        /* --------------------------------------------------------- */
        std::vector<float> hX(nPoints), hY(nPoints), hZ(nPoints);
        for (uint32_t i = 0; i < nPoints; i++)
        {
            hX[i] = static_cast<float>(pParams->padfX[i]);
            hY[i] = static_cast<float>(pParams->padfY[i]);
            hZ[i] = static_cast<float>(pParams->padfZ[i]);
        }

        /* --------------------------------------------------------- */
        /*  Wrap as MLX arrays                                       */
        /* --------------------------------------------------------- */
        auto ptX = mx::array(hX.data(), {static_cast<int>(nPoints)},
                             mx::float32);
        auto ptY = mx::array(hY.data(), {static_cast<int>(nPoints)},
                             mx::float32);
        auto ptZ = mx::array(hZ.data(), {static_cast<int>(nPoints)},
                             mx::float32);

        // Force evaluation so the host vectors remain valid
        mx::eval({ptX, ptY, ptZ});

        /* --------------------------------------------------------- */
        /*  Scalar constant arrays for grid geometry                 */
        /* --------------------------------------------------------- */
        auto nPtsArr = mx::array(static_cast<int>(nPoints));
        auto gridW = mx::array(nGridW);
        auto gridH = mx::array(nGridH);
        auto xMin = mx::array(static_cast<float>(pParams->dfXMin));
        auto yMin = mx::array(static_cast<float>(pParams->dfYMin));
        auto deltaX = mx::array(static_cast<float>(pParams->dfDeltaX));
        auto deltaY = mx::array(static_cast<float>(pParams->dfDeltaY));

        /* --------------------------------------------------------- */
        /*  Grid and threadgroup dimensions                          */
        /* --------------------------------------------------------- */
        const int nGridX = ((nTotal + 255) / 256) * 256;

        /* --------------------------------------------------------- */
        /*  Compile and run the Metal kernel                         */
        /* --------------------------------------------------------- */
        auto kernel = mx::fast::metal_kernel(
            "grid_idw",
            {"pts_x", "pts_y", "pts_z", "n_points", "grid_w", "grid_h",
             "x_min", "y_min", "dx", "dy"},
            {"out"},
            kGridIDW);

        auto result = kernel(
            {ptX, ptY, ptZ, nPtsArr, gridW, gridH, xMin, yMin, deltaX,
             deltaY},
            {{nTotal}},
            {nGridX, 1, 1},
            {256, 1, 1});

        mx::eval(result[0]);

        /* --------------------------------------------------------- */
        /*  Read back result from unified memory                     */
        /* --------------------------------------------------------- */
        const float *pResult = result[0].data<float>();
        memcpy(pParams->pafGrid, pResult,
               static_cast<size_t>(nTotal) * sizeof(float));
    }
    catch (const std::exception & /* e */)
    {
        return GDAL_MLX_ERR_KERNEL;
    }

    return GDAL_MLX_ERR_NONE;
}
