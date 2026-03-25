/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  Versioned C ABI contract between GDAL core and libgdal_mlx.dylib
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDAL_MLX_API_H_INCLUDED
#define GDAL_MLX_API_H_INCLUDED

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** ABI version -- bump when the struct layouts or function signatures change */
#define GDAL_MLX_ABI_VERSION 1

/************************************************************************/
/*                        GDALMLXPluginInfo                             */
/************************************************************************/

/** Information returned by GDALMLXPluginProbe(). */
typedef struct
{
    /** Must match GDAL_MLX_ABI_VERSION */
    int nABIVersion;
    /** MLX framework version (major * 100 + minor, e.g. 17 for 0.17) */
    int nMLXVersion;
    /** Number of GPU devices (always 1 on Apple Silicon) */
    int nDeviceCount;
    /** Name of the Apple Silicon chip (e.g. "Apple M3 Ultra") */
    char szDeviceName[256];
    /** Total unified memory in bytes (system RAM) */
    size_t nTotalMem;
    /** Number of GPU cores */
    int nGPUCoreCount;
} GDALMLXPluginInfo;

/************************************************************************/
/*                       Resampling algorithm                           */
/************************************************************************/

/** Resampling algorithm for GPU warp. Mirrors GDALResampleAlg subset. */
typedef enum
{
    GDAL_MLX_RESAMPLE_BILINEAR = 0,
    GDAL_MLX_RESAMPLE_CUBIC = 1,
    GDAL_MLX_RESAMPLE_LANCZOS = 2
} GDALMLXResampleAlg;

/************************************************************************/
/*                          Data types                                  */
/************************************************************************/

/** Pixel data types supported by the GPU warp. Mirrors GDALDataType subset. */
typedef enum
{
    GDAL_MLX_DT_BYTE = 0,    /* GDT_Byte    -- uint8  */
    GDAL_MLX_DT_UINT16 = 1,  /* GDT_UInt16  -- uint16 */
    GDAL_MLX_DT_INT16 = 2,   /* GDT_Int16   -- int16  */
    GDAL_MLX_DT_FLOAT32 = 3  /* GDT_Float32 -- float  */
} GDALMLXDataType;

/************************************************************************/
/*                     GDALMLXWarpParams                                */
/************************************************************************/

/** Parameters for a GPU warp resampling operation.
 *
 * The caller pre-computes the full coordinate mapping on CPU and passes
 * the source image + coordinate arrays.  The GPU performs resampling only.
 */
typedef struct
{
    /** Resampling algorithm */
    GDALMLXResampleAlg eResampleAlg;
    /** Pixel data type (same for source and destination) */
    GDALMLXDataType eDataType;

    /** Number of bands */
    int nBands;

    /** Source image width (pixels) */
    int nSrcXSize;
    /** Source image height (pixels) */
    int nSrcYSize;
    /** Array of nBands pointers to source band data (row-major, contiguous) */
    const void *const *papSrcBands;

    /** Destination image width (pixels) */
    int nDstXSize;
    /** Destination image height (pixels) */
    int nDstYSize;
    /** Array of nBands pointers to destination band data (output) */
    void *const *papDstBands;

    /** Pre-computed X source coordinates, size = nDstXSize * nDstYSize.
     *  padfDstToSrcX[y * nDstXSize + x] gives the source X coordinate
     *  for destination pixel (x, y). */
    const float *pafDstToSrcX;
    /** Pre-computed Y source coordinates, size = nDstXSize * nDstYSize. */
    const float *pafDstToSrcY;
    /** Validity mask, size = nDstXSize * nDstYSize.
     *  1 = valid coordinate, 0 = skip (no valid source mapping). */
    const int *panSuccess;

    /** If non-NULL and pafDstDensity[i] is >= 0, set it to 1.0f for
     *  successfully resampled pixels. Size = nDstXSize * nDstYSize. */
    float *pafDstDensity;
} GDALMLXWarpParams;

/************************************************************************/
/*                     GDALMLXGridIDWParams                             */
/************************************************************************/

/** Parameters for GPU IDW grid interpolation. */
typedef struct
{
    /** Power parameter (typically 2.0) */
    double dfPower;
    /** Smoothing parameter */
    double dfSmoothing;

    /** Number of source points */
    uint32_t nPoints;
    /** Source point X coordinates */
    const double *padfX;
    /** Source point Y coordinates */
    const double *padfY;
    /** Source point Z values */
    const double *padfZ;

    /** Output grid width */
    int nGridXSize;
    /** Output grid height */
    int nGridYSize;
    /** Grid origin X */
    double dfXMin;
    /** Grid origin Y */
    double dfYMin;
    /** Grid cell size X */
    double dfDeltaX;
    /** Grid cell size Y */
    double dfDeltaY;

    /** Output grid values (float32), size = nGridXSize * nGridYSize */
    float *pafGrid;
} GDALMLXGridIDWParams;

/************************************************************************/
/*                     GDALMLXDEMParams                                 */
/************************************************************************/

/** DEM processing mode. */
typedef enum
{
    GDAL_MLX_DEM_HILLSHADE = 0,
    GDAL_MLX_DEM_SLOPE = 1,
    GDAL_MLX_DEM_ASPECT = 2
} GDALMLXDEMMode;

/** Parameters for GPU DEM processing (hillshade / slope / aspect). */
typedef struct
{
    /** Processing mode */
    GDALMLXDEMMode eMode;
    /** Input elevation data (float32), row-major */
    const float *pafInput;
    /** Output data (float32), row-major */
    float *pafOutput;
    /** Raster width */
    int nXSize;
    /** Raster height */
    int nYSize;
    /** Cell size in X direction (georeferenced units) */
    double dfCellSizeX;
    /** Cell size in Y direction (georeferenced units) */
    double dfCellSizeY;
    /** Altitude of illumination source (degrees, for hillshade) */
    double dfAltitude;
    /** Azimuth of illumination source (degrees, for hillshade) */
    double dfAzimuth;
    /** Z factor (vertical exaggeration) */
    double dfZFactor;
    /** If non-zero, convert aspect from math convention to compass azimuth */
    int bAngleAsAzimuth;
    /** Slope output format: 1 = degrees, 0 = percent */
    int nSlopeFormat;
    /** Nodata value for flat areas in aspect output (typically -9999) */
    float fDstNoDataValue;
} GDALMLXDEMParams;

/************************************************************************/
/*                        Plugin entry points                           */
/************************************************************************/

/** Error codes returned by plugin functions. */
typedef enum
{
    GDAL_MLX_ERR_NONE = 0,           /* Success */
    GDAL_MLX_ERR_INVALID_PARAM = 1,  /* NULL params or device not available */
    GDAL_MLX_ERR_ALLOC = 2,          /* Memory allocation failed */
    GDAL_MLX_ERR_MEMCPY = 3,         /* Memory transfer failed (reserved) */
    GDAL_MLX_ERR_KERNEL = 4,         /* Kernel launch or execution error */
    GDAL_MLX_ERR_DOWNLOAD = 5,       /* Result readback failed (reserved) */
    GDAL_MLX_ERR_ABI_MISMATCH = 6    /* Plugin ABI version mismatch */
} GDALMLXError;

/** All functions return GDAL_MLX_ERR_NONE (0) on success, non-zero on error. */

/**
 * Probe the plugin: check ABI version, query Metal device.
 * First call lazily initializes the MLX/Metal context.
 * @return 0 on success, 1 if no Metal device, 6 if ABI mismatch.
 */
typedef int (*GDALMLXPluginProbeFn)(GDALMLXPluginInfo *pInfo);

/**
 * Perform GPU warp resampling.
 * Uses unified memory -- no explicit host/device transfers needed.
 * @return 0 on success.
 */
typedef int (*GDALMLXWarpResampleFn)(const GDALMLXWarpParams *pParams);

/**
 * Perform GPU IDW grid interpolation.
 * @return 0 on success.
 */
typedef int (*GDALMLXGridIDWFn)(const GDALMLXGridIDWParams *pParams);

/**
 * Perform GPU DEM processing (hillshade / slope / aspect).
 * @return 0 on success.
 */
typedef int (*GDALMLXDEMProcessFn)(const GDALMLXDEMParams *pParams);

/************************************************************************/
/*                    Exported symbol names                             */
/************************************************************************/

#define GDAL_MLX_SYMBOL_PROBE "GDALMLXPluginProbe"
#define GDAL_MLX_SYMBOL_WARP "GDALMLXWarpResample"
#define GDAL_MLX_SYMBOL_GRID_IDW "GDALMLXGridIDW"
#define GDAL_MLX_SYMBOL_DEM "GDALMLXDEMProcess"

/** Default plugin library name (macOS only) */
#define GDAL_MLX_PLUGIN_NAME "libgdal_mlx.dylib"

#ifdef __cplusplus
}
#endif

#endif /* GDAL_MLX_API_H_INCLUDED */
