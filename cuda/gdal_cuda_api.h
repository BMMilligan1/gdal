/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  Versioned C ABI contract between GDAL core and libgdal_cuda.so
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDAL_CUDA_API_H_INCLUDED
#define GDAL_CUDA_API_H_INCLUDED

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

/** ABI version -- bump when the struct layouts or function signatures change */
#define GDAL_CUDA_ABI_VERSION 1

/************************************************************************/
/*                        GDALCUDAPluginInfo                            */
/************************************************************************/

/** Information returned by GDALCUDAPluginProbe(). */
typedef struct
{
    /** Must match GDAL_CUDA_ABI_VERSION */
    int nABIVersion;
    /** CUDA driver version from cudaDriverGetVersion() */
    int nCUDADriverVersion;
    /** Number of CUDA-capable devices */
    int nDeviceCount;
    /** Name of the selected device */
    char szDeviceName[256];
    /** Total global memory in bytes */
    size_t nTotalMem;
    /** Compute capability major version */
    int nComputeMajor;
    /** Compute capability minor version */
    int nComputeMinor;
} GDALCUDAPluginInfo;

/************************************************************************/
/*                       Resampling algorithm                           */
/************************************************************************/

/** Resampling algorithm for GPU warp. Mirrors GDALResampleAlg subset. */
typedef enum
{
    GDAL_CUDA_RESAMPLE_BILINEAR = 0,
    GDAL_CUDA_RESAMPLE_CUBIC = 1,
    GDAL_CUDA_RESAMPLE_LANCZOS = 2
} GDALCUDAResampleAlg;

/************************************************************************/
/*                          Data types                                  */
/************************************************************************/

/** Pixel data types supported by the GPU warp. Mirrors GDALDataType subset. */
typedef enum
{
    GDAL_CUDA_DT_BYTE = 0,    /* GDT_Byte    -- uint8  */
    GDAL_CUDA_DT_UINT16 = 1,  /* GDT_UInt16  -- uint16 */
    GDAL_CUDA_DT_INT16 = 2,   /* GDT_Int16   -- int16  */
    GDAL_CUDA_DT_FLOAT32 = 3  /* GDT_Float32 -- float  */
} GDALCUDADataType;

/************************************************************************/
/*                     GDALCUDAWarpParams                               */
/************************************************************************/

/** Parameters for a GPU warp resampling operation.
 *
 * The caller pre-computes the full coordinate mapping on CPU and passes
 * the source image + coordinate arrays.  The GPU performs resampling only.
 */
typedef struct
{
    /** Resampling algorithm */
    GDALCUDAResampleAlg eResampleAlg;
    /** Pixel data type (same for source and destination) */
    GDALCUDADataType eDataType;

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
} GDALCUDAWarpParams;

/************************************************************************/
/*                     GDALCUDAGridIDWParams                            */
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
} GDALCUDAGridIDWParams;

/************************************************************************/
/*                     GDALCUDADEMParams                                */
/************************************************************************/

/** DEM processing mode. */
typedef enum
{
    GDAL_CUDA_DEM_HILLSHADE = 0,
    GDAL_CUDA_DEM_SLOPE = 1,
    GDAL_CUDA_DEM_ASPECT = 2
} GDALCUDADEMMode;

/** Parameters for GPU DEM processing (hillshade / slope / aspect). */
typedef struct
{
    /** Processing mode */
    GDALCUDADEMMode eMode;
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
} GDALCUDADEMParams;

/************************************************************************/
/*                        Plugin entry points                           */
/************************************************************************/

/** Error codes returned by plugin functions. */
typedef enum
{
    GDAL_CUDA_ERR_NONE = 0,           /* Success */
    GDAL_CUDA_ERR_INVALID_PARAM = 1,  /* NULL params or device not available */
    GDAL_CUDA_ERR_ALLOC = 2,          /* GPU or host memory allocation failed */
    GDAL_CUDA_ERR_MEMCPY = 3,         /* Host/device memory transfer failed */
    GDAL_CUDA_ERR_KERNEL = 4,         /* Kernel launch or execution error */
    GDAL_CUDA_ERR_DOWNLOAD = 5,       /* Device-to-host download failed */
    GDAL_CUDA_ERR_ABI_MISMATCH = 6    /* Plugin ABI version mismatch */
} GDALCUDAError;

/** All functions return GDAL_CUDA_ERR_NONE (0) on success, non-zero on error. */

/**
 * Probe the plugin: check ABI version, query CUDA device.
 * First call lazily initializes the CUDA context.
 * @return 0 on success, 1 if no CUDA device, 2 if ABI mismatch.
 */
typedef int (*GDALCUDAPluginProbeFn)(GDALCUDAPluginInfo *pInfo);

/**
 * Perform GPU warp resampling.
 * Source data and coordinate maps are uploaded; result is downloaded.
 * @return 0 on success.
 */
typedef int (*GDALCUDAWarpResampleFn)(const GDALCUDAWarpParams *pParams);

/**
 * Perform GPU IDW grid interpolation.
 * @return 0 on success.
 */
typedef int (*GDALCUDAGridIDWFn)(const GDALCUDAGridIDWParams *pParams);

/**
 * Perform GPU DEM processing (hillshade / slope / aspect).
 * @return 0 on success.
 */
typedef int (*GDALCUDADEMProcessFn)(const GDALCUDADEMParams *pParams);

/************************************************************************/
/*                    Exported symbol names                             */
/************************************************************************/

#define GDAL_CUDA_SYMBOL_PROBE "GDALCUDAPluginProbe"
#define GDAL_CUDA_SYMBOL_WARP "GDALCUDAWarpResample"
#define GDAL_CUDA_SYMBOL_GRID_IDW "GDALCUDAGridIDW"
#define GDAL_CUDA_SYMBOL_DEM "GDALCUDADEMProcess"

/** Default plugin library name */
#ifdef _WIN32
#define GDAL_CUDA_PLUGIN_NAME "gdal_cuda.dll"
#elif defined(__APPLE__)
#define GDAL_CUDA_PLUGIN_NAME "libgdal_cuda.dylib"
#else
#define GDAL_CUDA_PLUGIN_NAME "libgdal_cuda.so"
#endif

#ifdef __cplusplus
}
#endif

#endif /* GDAL_CUDA_API_H_INCLUDED */
