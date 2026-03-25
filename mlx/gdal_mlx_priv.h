/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  Internal header for the MLX plugin shared library.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDAL_MLX_PRIV_H_INCLUDED
#define GDAL_MLX_PRIV_H_INCLUDED

#include "gdal_mlx_api.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

/* ---- Device management (gdal_mlx_device.cpp) ---- */

/** Initialize MLX/Metal context lazily.  Thread-safe, idempotent. */
bool GDALMLXDeviceInit(void);

/** Check if MLX was successfully initialized. */
bool GDALMLXIsAvailable(void);

/** Get device info (only valid after successful init). */
const GDALMLXPluginInfo *GDALMLXGetInfo(void);

/* ---- Warp resampling (gdal_mlx_warp.cpp) ---- */

int GDALMLXWarpResampleImpl(const GDALMLXWarpParams *pParams);

/* ---- Grid IDW kernel (gdal_mlx_grid.cpp) ---- */

int GDALMLXGridIDWImpl(const GDALMLXGridIDWParams *pParams);

/* ---- DEM stencil kernel (gdal_mlx_dem.cpp) ---- */

int GDALMLXDEMProcessImpl(const GDALMLXDEMParams *pParams);

#ifdef __cplusplus
}
#endif

#endif /* GDAL_MLX_PRIV_H_INCLUDED */
