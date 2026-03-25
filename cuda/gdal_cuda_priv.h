/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  Internal header for the CUDA plugin shared library.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDAL_CUDA_PRIV_H_INCLUDED
#define GDAL_CUDA_PRIV_H_INCLUDED

#include "gdal_cuda_api.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

/* ---- Device management (gdal_cuda_device.cpp) ---- */

/** Initialize CUDA context lazily.  Thread-safe, idempotent. */
bool GDALCUDADeviceInit(int nDeviceIndex);

/** Check if CUDA was successfully initialized. */
bool GDALCUDAIsAvailable(void);

/** Get device info (only valid after successful init). */
const GDALCUDAPluginInfo *GDALCUDAGetInfo(void);

/* ---- GPU memory helpers (gdal_cuda_device.cpp) ---- */

void *GDALCUDAMalloc(size_t nBytes);
void GDALCUDAFree(void *p);
void *GDALCUDAMallocHost(size_t nBytes);
void GDALCUDAFreeHost(void *p);

/** Copy host → device. Returns 0 on success. */
int GDALCUDAMemcpyHtoD(void *dst, const void *src, size_t nBytes);
/** Copy device → host. Returns 0 on success. */
int GDALCUDAMemcpyDtoH(void *dst, const void *src, size_t nBytes);
/** Synchronize device. Returns 0 on success. */
int GDALCUDADeviceSynchronize(void);

/* ---- CUDA stream helpers (gdal_cuda_device.cpp) ---- */

/** Create a CUDA stream.  Returns NULL on failure. */
void *GDALCUDAStreamCreate(void);
/** Destroy a CUDA stream. */
void GDALCUDAStreamDestroy(void *stream);
/** Synchronize a CUDA stream. Returns 0 on success. */
int GDALCUDAStreamSynchronize(void *stream);
/** Async host → device copy on the given stream. Returns 0 on success. */
int GDALCUDAMemcpyHtoDAsync(void *dst, const void *src, size_t nBytes,
                             void *stream);
/** Async device → host copy on the given stream. Returns 0 on success. */
int GDALCUDAMemcpyDtoHAsync(void *dst, const void *src, size_t nBytes,
                             void *stream);

/* ---- Warp via NPP (gdal_cuda_warp.cpp) ---- */

int GDALCUDAWarpResampleImpl(const GDALCUDAWarpParams *pParams);

/* ---- Grid IDW kernel (gdal_cuda_grid.cu) ---- */

int GDALCUDAGridIDWImpl(const GDALCUDAGridIDWParams *pParams);

/* ---- DEM stencil kernel (gdal_cuda_dem.cu) ---- */

int GDALCUDADEMProcessImpl(const GDALCUDADEMParams *pParams);

#ifdef __cplusplus
}
#endif

#endif /* GDAL_CUDA_PRIV_H_INCLUDED */
