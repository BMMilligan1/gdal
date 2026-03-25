/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  Plugin C entry points -- exported symbols that GDAL core loads
 *           via CPLGetSymbol() / dlopen().
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdal_mlx_priv.h"

#include <cstdlib>
#include <cstring>

/* -------------------------------------------------------------------- */
/*                   Platform export macros                             */
/* -------------------------------------------------------------------- */

#define GDAL_MLX_EXPORT __attribute__((visibility("default")))

/* -------------------------------------------------------------------- */
/*                     GDALMLXPluginProbe                               */
/* -------------------------------------------------------------------- */

extern "C" GDAL_MLX_EXPORT int
GDALMLXPluginProbe(GDALMLXPluginInfo *pInfo)
{
    if (!pInfo)
        return GDAL_MLX_ERR_INVALID_PARAM;

    // Initialize MLX (lazy, idempotent)
    if (!GDALMLXDeviceInit())
    {
        memset(pInfo, 0, sizeof(*pInfo));
        return GDAL_MLX_ERR_INVALID_PARAM; // No Metal device
    }

    const GDALMLXPluginInfo *pInternal = GDALMLXGetInfo();
    if (!pInternal)
        return GDAL_MLX_ERR_INVALID_PARAM;

    // ABI version check
    memcpy(pInfo, pInternal, sizeof(*pInfo));
    if (pInfo->nABIVersion != GDAL_MLX_ABI_VERSION)
        return GDAL_MLX_ERR_ABI_MISMATCH;

    return GDAL_MLX_ERR_NONE;
}

/* -------------------------------------------------------------------- */
/*                    GDALMLXWarpResample                               */
/* -------------------------------------------------------------------- */

extern "C" GDAL_MLX_EXPORT int
GDALMLXWarpResample(const GDALMLXWarpParams *pParams)
{
    return GDALMLXWarpResampleImpl(pParams);
}

/* -------------------------------------------------------------------- */
/*                      GDALMLXGridIDW                                  */
/* -------------------------------------------------------------------- */

extern "C" GDAL_MLX_EXPORT int
GDALMLXGridIDW(const GDALMLXGridIDWParams *pParams)
{
    return GDALMLXGridIDWImpl(pParams);
}

/* -------------------------------------------------------------------- */
/*                     GDALMLXDEMProcess                                */
/* -------------------------------------------------------------------- */

extern "C" GDAL_MLX_EXPORT int
GDALMLXDEMProcess(const GDALMLXDEMParams *pParams)
{
    return GDALMLXDEMProcessImpl(pParams);
}
