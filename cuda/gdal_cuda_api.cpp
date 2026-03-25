/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  Plugin C entry points -- exported symbols that GDAL core loads
 *           via CPLGetSymbol() / dlopen().
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdal_cuda_priv.h"

#include <cstdlib>
#include <cstring>

/* -------------------------------------------------------------------- */
/*                   Platform export macros                             */
/* -------------------------------------------------------------------- */

#ifdef _WIN32
#define GDAL_CUDA_EXPORT __declspec(dllexport)
#else
#define GDAL_CUDA_EXPORT __attribute__((visibility("default")))
#endif

/* -------------------------------------------------------------------- */
/*                     GDALCUDAPluginProbe                              */
/* -------------------------------------------------------------------- */

extern "C" GDAL_CUDA_EXPORT int
GDALCUDAPluginProbe(GDALCUDAPluginInfo *pInfo)
{
    if (!pInfo)
        return GDAL_CUDA_ERR_INVALID_PARAM;

    // Read device index from environment
    int nDevice = 0;
    const char *pszDev = getenv("GDAL_CUDA_DEVICE");
    if (pszDev)
        nDevice = atoi(pszDev);

    // Initialize CUDA (lazy, idempotent)
    if (!GDALCUDADeviceInit(nDevice))
    {
        memset(pInfo, 0, sizeof(*pInfo));
        return GDAL_CUDA_ERR_INVALID_PARAM; // No CUDA device
    }

    const GDALCUDAPluginInfo *pInternal = GDALCUDAGetInfo();
    if (!pInternal)
        return GDAL_CUDA_ERR_INVALID_PARAM;

    // ABI version check
    memcpy(pInfo, pInternal, sizeof(*pInfo));
    if (pInfo->nABIVersion != GDAL_CUDA_ABI_VERSION)
        return GDAL_CUDA_ERR_ABI_MISMATCH;

    return GDAL_CUDA_ERR_NONE;
}

/* -------------------------------------------------------------------- */
/*                    GDALCUDAWarpResample                              */
/* -------------------------------------------------------------------- */

extern "C" GDAL_CUDA_EXPORT int
GDALCUDAWarpResample(const GDALCUDAWarpParams *pParams)
{
    return GDALCUDAWarpResampleImpl(pParams);
}

/* -------------------------------------------------------------------- */
/*                      GDALCUDAGridIDW                                 */
/* -------------------------------------------------------------------- */

extern "C" GDAL_CUDA_EXPORT int
GDALCUDAGridIDW(const GDALCUDAGridIDWParams *pParams)
{
    return GDALCUDAGridIDWImpl(pParams);
}

/* -------------------------------------------------------------------- */
/*                     GDALCUDADEMProcess                               */
/* -------------------------------------------------------------------- */

extern "C" GDAL_CUDA_EXPORT int
GDALCUDADEMProcess(const GDALCUDADEMParams *pParams)
{
    return GDALCUDADEMProcessImpl(pParams);
}
