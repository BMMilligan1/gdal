/******************************************************************************
 *
 * Project:  GDAL DEM Utilities
 * Purpose:  CUDA GPU dispatch interface for DEM processing
 *           (hillshade, slope, aspect).
 *           Pure C++ -- no CUDA headers required.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDALDEM_CUDA_H_INCLUDED
#define GDALDEM_CUDA_H_INCLUDED

#include "cpl_error.h"
#include "gdal.h"

/**
 * DEM processing mode for CUDA dispatch.
 */
enum GDALDEMCUDAMode
{
    GDALDEM_CUDA_HILLSHADE = 0,
    GDALDEM_CUDA_SLOPE = 1,
    GDALDEM_CUDA_ASPECT = 2
};

/**
 * Check whether CUDA GPU DEM processing is available and suitable.
 *
 * Returns TRUE if:
 *  - GDAL_USE_CUDA config option is not NO
 *  - The libgdal_cuda plugin can be loaded and reports a working device
 *  - The raster exceeds the minimum pixel threshold
 *  - The data type is Float32 (GPU kernel only supports float32 input)
 *  - Horn's method is used (not Zevenbergen-Thorne)
 *  - Standard hillshade (not combined, not Igor, not multidirectional)
 */
bool GDALDEMCUDAIsAvailable(int nXSize, int nYSize);

/**
 * Perform DEM processing (hillshade, slope, or aspect) on GPU.
 *
 * Reads the entire source band into memory, runs the GPU kernel,
 * and writes the result to the destination band.
 *
 * @param hSrcBand    Source elevation band (Float32).
 * @param hDstBand    Destination output band.
 * @param eMode       Processing mode (hillshade, slope, or aspect).
 * @param dfCellSizeX Cell size in X direction (georeferenced units).
 * @param dfCellSizeY Cell size in Y direction (georeferenced units).
 * @param dfAltitude  Sun altitude for hillshade (degrees).
 * @param dfAzimuth   Sun azimuth for hillshade (degrees).
 * @param dfZFactor   Vertical exaggeration factor.
 * @param bAngleAsAzimuth  Convert aspect to compass azimuth.
 * @param nSlopeFormat     Slope format: 1=degrees, 0=percent.
 * @param fDstNoDataValue  Nodata value for flat areas in aspect.
 * @param pfnProgress Progress callback (may be NULL).
 * @param pProgressArg Progress callback argument.
 * @return CE_None on success, CE_Failure on error (caller should fall back
 *         to CPU path).
 */
CPLErr GDALDEMCUDAProcess(GDALRasterBandH hSrcBand, GDALRasterBandH hDstBand,
                          GDALDEMCUDAMode eMode, double dfCellSizeX,
                          double dfCellSizeY, double dfAltitude,
                          double dfAzimuth, double dfZFactor,
                          int bAngleAsAzimuth, int nSlopeFormat,
                          float fDstNoDataValue, GDALProgressFunc pfnProgress,
                          void *pProgressArg);

#endif /* GDALDEM_CUDA_H_INCLUDED */
