/******************************************************************************
 *
 * Project:  GDAL Warp API
 * Purpose:  CUDA GPU dispatch interface for warp resampling.
 *           Pure C++ -- no CUDA headers required.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDALWARPKERNEL_CUDA_H_INCLUDED
#define GDALWARPKERNEL_CUDA_H_INCLUDED

#include "gdalwarper.h"

/**
 * Check whether CUDA GPU warp is available and suitable for the given kernel.
 *
 * Returns TRUE if:
 *  - GDAL_USE_CUDA config option is not NO
 *  - The libgdal_cuda plugin can be loaded and reports a working device
 *  - The kernel's resample algorithm and data type are supported
 *  - The no-masks fast path is active
 *  - The destination image exceeds the minimum pixel threshold
 *
 * This function is cheap to call -- it caches the plugin probe result.
 */
bool GWKCUDAIsAvailable(const GDALWarpKernel *poWK);

/**
 * Perform the warp resampling on GPU.
 *
 * This function:
 *  1. Pre-computes the full coordinate mapping on CPU via pfnTransformer
 *  2. Marshals source image + coordinate arrays to the GPU plugin
 *  3. Calls the GPU resampling kernel (NPP nppiRemap)
 *  4. Copies results back to the destination image buffers
 *
 * @param poWK  The warp kernel with all data populated.
 * @return CE_None on success, CE_Failure on error (caller should fall back
 *         to CPU path).
 */
CPLErr GWKCUDAPerformWarp(GDALWarpKernel *poWK);

#endif /* GDALWARPKERNEL_CUDA_H_INCLUDED */
