/******************************************************************************
 *
 * Project:  GDAL Grid API
 * Purpose:  CUDA GPU dispatch interface for grid IDW interpolation.
 *           Pure C++ -- no CUDA headers required.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDALGRID_CUDA_H_INCLUDED
#define GDALGRID_CUDA_H_INCLUDED

#include "cpl_error.h"
#include "gdal.h"
#include "gdal_alg.h"

#include <cstdint>

/**
 * Check whether CUDA GPU grid IDW is available and suitable.
 *
 * Returns TRUE if:
 *  - GDAL_USE_CUDA config option is not NO
 *  - The libgdal_cuda plugin can be loaded and reports a working device
 *  - The algorithm is IDW power=2, no smoothing, no search radius
 *  - The output grid exceeds the minimum pixel threshold
 *
 * This function is cheap to call -- it caches the plugin probe result.
 */
bool GDALGridCUDAIsAvailable(GDALGridAlgorithm eAlgorithm,
                             const void *poOptions, uint32_t nPoints,
                             uint32_t nXSize, uint32_t nYSize);

/**
 * Perform grid IDW interpolation on GPU.
 *
 * This function:
 *  1. Marshals source points and grid geometry to the GPU plugin
 *  2. Calls the GPU IDW kernel
 *  3. Copies results back to the output grid buffer
 *
 * @param poOptions  IDW algorithm options.
 * @param nPoints    Number of source points.
 * @param padfX      Source X coordinates.
 * @param padfY      Source Y coordinates.
 * @param padfZ      Source Z values.
 * @param dfXMin     Grid origin X.
 * @param dfYMin     Grid origin Y.
 * @param dfDeltaX   Grid cell size X.
 * @param dfDeltaY   Grid cell size Y.
 * @param nXSize     Grid width.
 * @param nYSize     Grid height.
 * @param eType      Output data type.
 * @param pData      Output buffer.
 * @param pfnProgress Progress callback (may be NULL).
 * @param pProgressArg Progress callback argument.
 * @return CE_None on success, CE_Failure on error (caller should fall back
 *         to CPU path).
 */
CPLErr GDALGridCUDAPerformIDW(const void *poOptions, uint32_t nPoints,
                              const double *padfX, const double *padfY,
                              const double *padfZ, double dfXMin,
                              double dfYMin, double dfDeltaX, double dfDeltaY,
                              uint32_t nXSize, uint32_t nYSize,
                              GDALDataType eType, void *pData,
                              GDALProgressFunc pfnProgress,
                              void *pProgressArg);

#endif /* GDALGRID_CUDA_H_INCLUDED */
