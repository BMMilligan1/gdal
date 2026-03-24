/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  CUDA DEM processing kernels (hillshade, slope, aspect).
 *           Classic 3x3 stencil pattern with shared-memory tiling.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

/*
 * Mirrors the CPU implementation in apps/gdaldem_lib.cpp
 * (GDALGeneric3x3Processing / GDALHillshadeAlg / etc.)
 *
 * Shared memory tile: (BLOCK_W+2) x (BLOCK_H+2) to include the 1-pixel
 * halo needed for the 3x3 stencil.
 *
 * Thread block: BLOCK_W x BLOCK_H threads, each producing one output pixel.
 */

#include "gdal_cuda_priv.h"

#include <cuda_runtime.h>
#include <cmath>

/* -------------------------------------------------------------------- */
/*                         Block dimensions                             */
/* -------------------------------------------------------------------- */

#define DEM_BLOCK_W 16
#define DEM_BLOCK_H 16

/* -------------------------------------------------------------------- */
/*           Load a 3x3 neighborhood from shared memory                 */
/* -------------------------------------------------------------------- */

/*
 * Horn's method window indices (matching GDAL's convention):
 *
 *   [0] [1] [2]       a  b  c
 *   [3] [4] [5]  ==   d  e  f
 *   [6] [7] [8]       g  h  i
 *
 * Stored in row-major in the shared tile with +1 offset for the halo.
 */

/* -------------------------------------------------------------------- */
/*                      Hillshade kernel                                */
/* -------------------------------------------------------------------- */

__global__ void gdal_cuda_hillshade_kernel(
    const float *__restrict__ pafInput, float *__restrict__ pafOutput,
    int nXSize, int nYSize, float fCellSizeX, float fCellSizeY,
    float fZFactor, float fSinAlt, float fCosAltTimesAzRadX,
    float fCosAltTimesAzRadY)
{
    // Shared memory tile with 1-pixel halo
    __shared__ float tile[(DEM_BLOCK_H + 2)][(DEM_BLOCK_W + 2)];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * DEM_BLOCK_W + tx;
    const int gy = blockIdx.y * DEM_BLOCK_H + ty;

    // Load center of tile
    const int sx = tx + 1;
    const int sy = ty + 1;

    auto clampLoad = [&](int x, int y) -> float
    {
        x = max(0, min(x, nXSize - 1));
        y = max(0, min(y, nYSize - 1));
        return pafInput[y * nXSize + x];
    };

    // Each thread loads its own pixel
    tile[sy][sx] = clampLoad(gx, gy);

    // Load halo pixels (border threads handle edges)
    if (tx == 0)
        tile[sy][0] = clampLoad(gx - 1, gy);
    if (tx == DEM_BLOCK_W - 1 || gx == nXSize - 1)
        tile[sy][sx + 1] = clampLoad(gx + 1, gy);
    if (ty == 0)
        tile[0][sx] = clampLoad(gx, gy - 1);
    if (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1)
        tile[sy + 1][sx] = clampLoad(gx, gy + 1);

    // Corners
    if (tx == 0 && ty == 0)
        tile[0][0] = clampLoad(gx - 1, gy - 1);
    if ((tx == DEM_BLOCK_W - 1 || gx == nXSize - 1) && ty == 0)
        tile[0][sx + 1] = clampLoad(gx + 1, gy - 1);
    if (tx == 0 && (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1))
        tile[sy + 1][0] = clampLoad(gx - 1, gy + 1);
    if ((tx == DEM_BLOCK_W - 1 || gx == nXSize - 1) &&
        (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1))
        tile[sy + 1][sx + 1] = clampLoad(gx + 1, gy + 1);

    __syncthreads();

    if (gx >= nXSize || gy >= nYSize)
        return;

    // Read 3x3 neighborhood
    const float a = tile[sy - 1][sx - 1];
    const float b = tile[sy - 1][sx];
    const float c = tile[sy - 1][sx + 1];
    const float d = tile[sy][sx - 1];
    // e = center, not needed for gradient
    const float f = tile[sy][sx + 1];
    const float g = tile[sy + 1][sx - 1];
    const float h = tile[sy + 1][sx];
    const float i = tile[sy + 1][sx + 1];

    // Horn's method for gradient
    const float dZdX =
        ((c + 2.0f * f + i) - (a + 2.0f * d + g)) / (8.0f * fCellSizeX);
    const float dZdY =
        ((g + 2.0f * h + i) - (a + 2.0f * b + c)) / (8.0f * fCellSizeY);

    const float slopeRad =
        atanf(fZFactor * sqrtf(dZdX * dZdX + dZdY * dZdY));

    // Hillshade formula
    float shade =
        fSinAlt * cosf(slopeRad) +
        (fCosAltTimesAzRadX * dZdX - fCosAltTimesAzRadY * dZdY) *
            fZFactor / sqrtf(1.0f + fZFactor * fZFactor *
                                        (dZdX * dZdX + dZdY * dZdY));

    shade = fmaxf(0.0f, shade) * 254.0f + 1.0f;

    pafOutput[gy * nXSize + gx] = shade;
}

/* -------------------------------------------------------------------- */
/*                       Slope kernel                                   */
/* -------------------------------------------------------------------- */

__global__ void gdal_cuda_slope_kernel(const float *__restrict__ pafInput,
                                       float *__restrict__ pafOutput,
                                       int nXSize, int nYSize,
                                       float fCellSizeX, float fCellSizeY,
                                       float fZFactor)
{
    __shared__ float tile[(DEM_BLOCK_H + 2)][(DEM_BLOCK_W + 2)];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * DEM_BLOCK_W + tx;
    const int gy = blockIdx.y * DEM_BLOCK_H + ty;
    const int sx = tx + 1;
    const int sy = ty + 1;

    auto clampLoad = [&](int x, int y) -> float
    {
        x = max(0, min(x, nXSize - 1));
        y = max(0, min(y, nYSize - 1));
        return pafInput[y * nXSize + x];
    };

    tile[sy][sx] = clampLoad(gx, gy);
    if (tx == 0)
        tile[sy][0] = clampLoad(gx - 1, gy);
    if (tx == DEM_BLOCK_W - 1 || gx == nXSize - 1)
        tile[sy][sx + 1] = clampLoad(gx + 1, gy);
    if (ty == 0)
        tile[0][sx] = clampLoad(gx, gy - 1);
    if (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1)
        tile[sy + 1][sx] = clampLoad(gx, gy + 1);
    if (tx == 0 && ty == 0)
        tile[0][0] = clampLoad(gx - 1, gy - 1);
    if ((tx == DEM_BLOCK_W - 1 || gx == nXSize - 1) && ty == 0)
        tile[0][sx + 1] = clampLoad(gx + 1, gy - 1);
    if (tx == 0 && (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1))
        tile[sy + 1][0] = clampLoad(gx - 1, gy + 1);
    if ((tx == DEM_BLOCK_W - 1 || gx == nXSize - 1) &&
        (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1))
        tile[sy + 1][sx + 1] = clampLoad(gx + 1, gy + 1);

    __syncthreads();

    if (gx >= nXSize || gy >= nYSize)
        return;

    const float a = tile[sy - 1][sx - 1];
    const float b = tile[sy - 1][sx];
    const float c = tile[sy - 1][sx + 1];
    const float d = tile[sy][sx - 1];
    const float f = tile[sy][sx + 1];
    const float g = tile[sy + 1][sx - 1];
    const float h = tile[sy + 1][sx];
    const float i = tile[sy + 1][sx + 1];

    const float dZdX =
        ((c + 2.0f * f + i) - (a + 2.0f * d + g)) / (8.0f * fCellSizeX);
    const float dZdY =
        ((g + 2.0f * h + i) - (a + 2.0f * b + c)) / (8.0f * fCellSizeY);

    // Slope in degrees
    const float slopeDeg =
        atanf(fZFactor * sqrtf(dZdX * dZdX + dZdY * dZdY)) * (180.0f / 3.14159265358979323846f);

    pafOutput[gy * nXSize + gx] = slopeDeg;
}

/* -------------------------------------------------------------------- */
/*                       Aspect kernel                                  */
/* -------------------------------------------------------------------- */

__global__ void gdal_cuda_aspect_kernel(const float *__restrict__ pafInput,
                                        float *__restrict__ pafOutput,
                                        int nXSize, int nYSize,
                                        float fCellSizeX, float fCellSizeY,
                                        float fZFactor)
{
    __shared__ float tile[(DEM_BLOCK_H + 2)][(DEM_BLOCK_W + 2)];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * DEM_BLOCK_W + tx;
    const int gy = blockIdx.y * DEM_BLOCK_H + ty;
    const int sx = tx + 1;
    const int sy = ty + 1;

    auto clampLoad = [&](int x, int y) -> float
    {
        x = max(0, min(x, nXSize - 1));
        y = max(0, min(y, nYSize - 1));
        return pafInput[y * nXSize + x];
    };

    tile[sy][sx] = clampLoad(gx, gy);
    if (tx == 0)
        tile[sy][0] = clampLoad(gx - 1, gy);
    if (tx == DEM_BLOCK_W - 1 || gx == nXSize - 1)
        tile[sy][sx + 1] = clampLoad(gx + 1, gy);
    if (ty == 0)
        tile[0][sx] = clampLoad(gx, gy - 1);
    if (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1)
        tile[sy + 1][sx] = clampLoad(gx, gy + 1);
    if (tx == 0 && ty == 0)
        tile[0][0] = clampLoad(gx - 1, gy - 1);
    if ((tx == DEM_BLOCK_W - 1 || gx == nXSize - 1) && ty == 0)
        tile[0][sx + 1] = clampLoad(gx + 1, gy - 1);
    if (tx == 0 && (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1))
        tile[sy + 1][0] = clampLoad(gx - 1, gy + 1);
    if ((tx == DEM_BLOCK_W - 1 || gx == nXSize - 1) &&
        (ty == DEM_BLOCK_H - 1 || gy == nYSize - 1))
        tile[sy + 1][sx + 1] = clampLoad(gx + 1, gy + 1);

    __syncthreads();

    if (gx >= nXSize || gy >= nYSize)
        return;

    const float a = tile[sy - 1][sx - 1];
    const float b = tile[sy - 1][sx];
    const float c = tile[sy - 1][sx + 1];
    const float d = tile[sy][sx - 1];
    const float f = tile[sy][sx + 1];
    const float g = tile[sy + 1][sx - 1];
    const float h = tile[sy + 1][sx];
    const float i = tile[sy + 1][sx + 1];

    const float dZdX =
        ((c + 2.0f * f + i) - (a + 2.0f * d + g)) / (8.0f * fCellSizeX);
    const float dZdY =
        ((g + 2.0f * h + i) - (a + 2.0f * b + c)) / (8.0f * fCellSizeY);

    constexpr float RAD2DEG = 180.0f / 3.14159265358979323846f;

    float aspect;
    if (dZdX == 0.0f && dZdY == 0.0f)
    {
        // Flat area
        aspect = -1.0f;
    }
    else
    {
        aspect = atan2f(dZdY, -dZdX) * RAD2DEG;
        if (aspect < 0.0f)
            aspect += 360.0f;
        // Convert from math convention to compass convention
        aspect = fmodf(90.0f - aspect + 360.0f, 360.0f);
    }

    pafOutput[gy * nXSize + gx] = aspect;
}

/* -------------------------------------------------------------------- */
/*                      Host-side launcher                              */
/* -------------------------------------------------------------------- */

int GDALCUDADEMProcessImpl(const GDALCUDADEMParams *pParams)
{
    if (!pParams || !GDALCUDAIsAvailable())
        return 1;

    const int nXSize = pParams->nXSize;
    const int nYSize = pParams->nYSize;
    if (nXSize < 3 || nYSize < 3)
        return 1; // Too small for 3x3 stencil

    const size_t nPixels = static_cast<size_t>(nXSize) * nYSize;
    const size_t nBytes = nPixels * sizeof(float);

    // Allocate GPU buffers
    float *d_input = static_cast<float *>(GDALCUDAMalloc(nBytes));
    float *d_output = static_cast<float *>(GDALCUDAMalloc(nBytes));
    if (!d_input || !d_output)
    {
        GDALCUDAFree(d_input);
        GDALCUDAFree(d_output);
        return 2;
    }

    // Upload input
    if (GDALCUDAMemcpyHtoD(d_input, pParams->pafInput, nBytes) != 0)
    {
        GDALCUDAFree(d_input);
        GDALCUDAFree(d_output);
        return 3;
    }

    const dim3 block(DEM_BLOCK_W, DEM_BLOCK_H);
    const dim3 grid((nXSize + DEM_BLOCK_W - 1) / DEM_BLOCK_W,
                    (nYSize + DEM_BLOCK_H - 1) / DEM_BLOCK_H);

    const float fCellSizeX = static_cast<float>(pParams->dfCellSizeX);
    const float fCellSizeY = static_cast<float>(pParams->dfCellSizeY);
    const float fZFactor = static_cast<float>(pParams->dfZFactor);

    switch (pParams->eMode)
    {
        case GDAL_CUDA_DEM_HILLSHADE:
        {
            constexpr float DEG2RAD = 3.14159265358979323846f / 180.0f;
            const float fAltRad =
                static_cast<float>(pParams->dfAltitude) * DEG2RAD;
            const float fAzRad =
                static_cast<float>(pParams->dfAzimuth) * DEG2RAD;
            const float fSinAlt = sinf(fAltRad);
            const float fCosAltTimesAzRadX = cosf(fAltRad) * sinf(fAzRad);
            const float fCosAltTimesAzRadY = cosf(fAltRad) * cosf(fAzRad);

            gdal_cuda_hillshade_kernel<<<grid, block>>>(
                d_input, d_output, nXSize, nYSize, fCellSizeX, fCellSizeY,
                fZFactor, fSinAlt, fCosAltTimesAzRadX, fCosAltTimesAzRadY);
            break;
        }
        case GDAL_CUDA_DEM_SLOPE:
            gdal_cuda_slope_kernel<<<grid, block>>>(
                d_input, d_output, nXSize, nYSize, fCellSizeX, fCellSizeY,
                fZFactor);
            break;
        case GDAL_CUDA_DEM_ASPECT:
            gdal_cuda_aspect_kernel<<<grid, block>>>(
                d_input, d_output, nXSize, nYSize, fCellSizeX, fCellSizeY,
                fZFactor);
            break;
        default:
            GDALCUDAFree(d_input);
            GDALCUDAFree(d_output);
            return 1;
    }

    int nResult = 0;
    if (cudaDeviceSynchronize() != cudaSuccess)
    {
        nResult = 4;
    }
    else
    {
        if (GDALCUDAMemcpyDtoH(pParams->pafOutput, d_output, nBytes) != 0)
            nResult = 5;
    }

    GDALCUDAFree(d_input);
    GDALCUDAFree(d_output);

    return nResult;
}
