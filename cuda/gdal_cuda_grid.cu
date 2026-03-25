/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  CUDA IDW (Inverse Distance Weighted) grid interpolation kernel.
 *           No NPP equivalent exists for scattered-point interpolation.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

/*
 * Algorithm:  IDW with power=2, no smoothing, no search radius limit.
 * Mirrors:    GDALGridInverseDistanceToAPower2NoSmoothingNoSearchAVX()
 *             in alg/gdalgridavx.cpp
 *
 * One CUDA thread per output grid node.  Source points are loaded into
 * shared memory in tiles for memory coalescing.
 *
 * When source point count <= 16384 (64 KB at float precision), we also
 * store them in constant memory for the fastest possible access pattern.
 */

#include "gdal_cuda_priv.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

/* -------------------------------------------------------------------- */
/*                    Constants / tuning knobs                          */
/* -------------------------------------------------------------------- */

#define IDW_BLOCK_SIZE 256
#define IDW_TILE_SIZE 256

static_assert(IDW_BLOCK_SIZE == IDW_TILE_SIZE,
              "IDW_BLOCK_SIZE must equal IDW_TILE_SIZE for shared memory tiling");

/** Maximum points that fit in constant memory (64 KB / 12 bytes/point). */
#define IDW_CONST_MEM_MAX_POINTS 5400

/* -------------------------------------------------------------------- */
/*              Constant memory for small point sets                    */
/* -------------------------------------------------------------------- */

__constant__ float g_constX[IDW_CONST_MEM_MAX_POINTS];
__constant__ float g_constY[IDW_CONST_MEM_MAX_POINTS];
__constant__ float g_constZ[IDW_CONST_MEM_MAX_POINTS];

/* -------------------------------------------------------------------- */
/*             IDW kernel -- shared-memory tiled version                */
/* -------------------------------------------------------------------- */

__global__ void gdal_cuda_idw_kernel(const float *__restrict__ pafX,
                                     const float *__restrict__ pafY,
                                     const float *__restrict__ pafZ,
                                     uint32_t nPoints, int nGridXSize,
                                     int nGridYSize, double dfXMin,
                                     double dfYMin, double dfDeltaX,
                                     double dfDeltaY, float *__restrict__ pafGrid)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int nTotal = nGridXSize * nGridYSize;
    if (idx >= nTotal)
        return;

    const int iX = idx % nGridXSize;
    const int iY = idx / nGridXSize;

    const float fXPoint = static_cast<float>(dfXMin + iX * dfDeltaX);
    const float fYPoint = static_cast<float>(dfYMin + iY * dfDeltaY);
    const float fEpsilon = 1.0e-13f;

    float fNominator = 0.0f;
    float fDenominator = 0.0f;
    bool bExact = false;
    float fExactZ = 0.0f;

    __shared__ float s_x[IDW_TILE_SIZE];
    __shared__ float s_y[IDW_TILE_SIZE];
    __shared__ float s_z[IDW_TILE_SIZE];

    for (uint32_t tileStart = 0; tileStart < nPoints;
         tileStart += IDW_TILE_SIZE)
    {
        // Cooperative load into shared memory
        const uint32_t loadIdx = tileStart + threadIdx.x;
        if (loadIdx < nPoints)
        {
            s_x[threadIdx.x] = pafX[loadIdx];
            s_y[threadIdx.x] = pafY[loadIdx];
            s_z[threadIdx.x] = pafZ[loadIdx];
        }
        __syncthreads();

        const uint32_t tileEnd =
            min(static_cast<uint32_t>(IDW_TILE_SIZE), nPoints - tileStart);
        for (uint32_t j = 0; j < tileEnd && !bExact; j++)
        {
            const float rx = s_x[j] - fXPoint;
            const float ry = s_y[j] - fYPoint;
            const float r2 = rx * rx + ry * ry;
            if (r2 < fEpsilon)
            {
                bExact = true;
                fExactZ = s_z[j];
            }
            else
            {
                const float invR2 = 1.0f / r2;
                fNominator += invR2 * s_z[j];
                fDenominator += invR2;
            }
        }
        __syncthreads();
    }

    if (bExact)
        pafGrid[idx] = fExactZ;
    else if (fDenominator > 0.0f)
        pafGrid[idx] = fNominator / fDenominator;
    else
        pafGrid[idx] = 0.0f;
}

/* -------------------------------------------------------------------- */
/*       IDW kernel -- constant-memory version for small point sets     */
/* -------------------------------------------------------------------- */

__global__ void gdal_cuda_idw_const_kernel(uint32_t nPoints, int nGridXSize,
                                           int nGridYSize, double dfXMin,
                                           double dfYMin, double dfDeltaX,
                                           double dfDeltaY,
                                           float *__restrict__ pafGrid)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int nTotal = nGridXSize * nGridYSize;
    if (idx >= nTotal)
        return;

    const int iX = idx % nGridXSize;
    const int iY = idx / nGridXSize;

    const float fXPoint = static_cast<float>(dfXMin + iX * dfDeltaX);
    const float fYPoint = static_cast<float>(dfYMin + iY * dfDeltaY);
    const float fEpsilon = 1.0e-13f;

    float fNominator = 0.0f;
    float fDenominator = 0.0f;

    for (uint32_t i = 0; i < nPoints; i++)
    {
        const float rx = g_constX[i] - fXPoint;
        const float ry = g_constY[i] - fYPoint;
        const float r2 = rx * rx + ry * ry;
        if (r2 < fEpsilon)
        {
            pafGrid[idx] = g_constZ[i];
            return;
        }
        const float invR2 = 1.0f / r2;
        fNominator += invR2 * g_constZ[i];
        fDenominator += invR2;
    }

    pafGrid[idx] =
        (fDenominator > 0.0f) ? fNominator / fDenominator : 0.0f;
}

/* -------------------------------------------------------------------- */
/*                     Host-side launcher                               */
/* -------------------------------------------------------------------- */

int GDALCUDAGridIDWImpl(const GDALCUDAGridIDWParams *pParams)
{
    if (!pParams || !GDALCUDAIsAvailable())
        return GDAL_CUDA_ERR_INVALID_PARAM;

    const uint32_t nPoints = pParams->nPoints;
    const int nGridW = pParams->nGridXSize;
    const int nGridH = pParams->nGridYSize;
    const int nTotal = nGridW * nGridH;
    if (nTotal == 0 || nPoints == 0)
        return GDAL_CUDA_ERR_NONE;

    const size_t nGridBytes = static_cast<size_t>(nTotal) * sizeof(float);
    const size_t nPtBytes = static_cast<size_t>(nPoints) * sizeof(float);

    // Create per-call stream for thread safety
    void *hStream = GDALCUDAStreamCreate();
    if (!hStream)
    {
        fprintf(stderr,
                "GDAL CUDA grid: cudaStreamCreate failed, using default "
                "stream (thread isolation lost)\n");
    }

    // GPU resource declarations (all NULL for goto-cleanup)
    float *d_grid = nullptr;
    float *d_pts = nullptr;  // Coalesced buffer for X, Y, Z arrays
    float *h_x = nullptr;
    float *h_y = nullptr;
    float *h_z = nullptr;
    int nResult = GDAL_CUDA_ERR_NONE;

    // Convert source points to float32 for GPU
    h_x = static_cast<float *>(malloc(nPtBytes));
    h_y = static_cast<float *>(malloc(nPtBytes));
    h_z = static_cast<float *>(malloc(nPtBytes));
    if (!h_x || !h_y || !h_z)
    {
        nResult = GDAL_CUDA_ERR_ALLOC;
        goto cleanup;
    }

    for (uint32_t i = 0; i < nPoints; i++)
    {
        h_x[i] = static_cast<float>(pParams->padfX[i]);
        h_y[i] = static_cast<float>(pParams->padfY[i]);
        h_z[i] = static_cast<float>(pParams->padfZ[i]);
    }

    // Allocate GPU output
    d_grid = static_cast<float *>(GDALCUDAMalloc(nGridBytes));
    if (!d_grid)
    {
        nResult = GDAL_CUDA_ERR_ALLOC;
        goto cleanup;
    }

    {
        const dim3 block(IDW_BLOCK_SIZE);
        const dim3 grid((nTotal + IDW_BLOCK_SIZE - 1) / IDW_BLOCK_SIZE);

        if (nPoints <= IDW_CONST_MEM_MAX_POINTS)
        {
            // Small point set -- use constant memory
            if (cudaMemcpyToSymbol(g_constX, h_x, nPtBytes) != cudaSuccess ||
                cudaMemcpyToSymbol(g_constY, h_y, nPtBytes) != cudaSuccess ||
                cudaMemcpyToSymbol(g_constZ, h_z, nPtBytes) != cudaSuccess)
            {
                nResult = GDAL_CUDA_ERR_MEMCPY;
                goto cleanup;
            }

            if (hStream)
            {
                gdal_cuda_idw_const_kernel<<<grid, block, 0,
                                             static_cast<cudaStream_t>(
                                                 hStream)>>>(
                    nPoints, nGridW, nGridH, pParams->dfXMin, pParams->dfYMin,
                    pParams->dfDeltaX, pParams->dfDeltaY, d_grid);
            }
            else
            {
                gdal_cuda_idw_const_kernel<<<grid, block>>>(
                    nPoints, nGridW, nGridH, pParams->dfXMin, pParams->dfYMin,
                    pParams->dfDeltaX, pParams->dfDeltaY, d_grid);
            }

            if (cudaGetLastError() != cudaSuccess)
            {
                nResult = GDAL_CUDA_ERR_KERNEL;
                goto cleanup;
            }
        }
        else
        {
            // Large point set -- coalesce X, Y, Z into a single GPU allocation
            const size_t nTotalPtBytes = nPtBytes * 3;
            d_pts = static_cast<float *>(GDALCUDAMalloc(nTotalPtBytes));
            if (!d_pts)
            {
                nResult = GDAL_CUDA_ERR_ALLOC;
                goto cleanup;
            }

            float *d_x = d_pts;
            float *d_y = d_pts + nPoints;
            float *d_z = d_pts + nPoints * 2;

            if (GDALCUDAMemcpyHtoD(d_x, h_x, nPtBytes) != 0 ||
                GDALCUDAMemcpyHtoD(d_y, h_y, nPtBytes) != 0 ||
                GDALCUDAMemcpyHtoD(d_z, h_z, nPtBytes) != 0)
            {
                nResult = GDAL_CUDA_ERR_MEMCPY;
                goto cleanup;
            }

            if (hStream)
            {
                gdal_cuda_idw_kernel<<<grid, block, 0,
                                       static_cast<cudaStream_t>(hStream)>>>(
                    d_x, d_y, d_z, nPoints, nGridW, nGridH, pParams->dfXMin,
                    pParams->dfYMin, pParams->dfDeltaX, pParams->dfDeltaY,
                    d_grid);
            }
            else
            {
                gdal_cuda_idw_kernel<<<grid, block>>>(
                    d_x, d_y, d_z, nPoints, nGridW, nGridH, pParams->dfXMin,
                    pParams->dfYMin, pParams->dfDeltaX, pParams->dfDeltaY,
                    d_grid);
            }

            if (cudaGetLastError() != cudaSuccess)
            {
                nResult = GDAL_CUDA_ERR_KERNEL;
                goto cleanup;
            }
        }
    }

    // Synchronize and check for errors
    if (hStream)
    {
        if (GDALCUDAStreamSynchronize(hStream) != 0)
        {
            nResult = GDAL_CUDA_ERR_KERNEL;
            goto cleanup;
        }
    }
    else
    {
        if (cudaDeviceSynchronize() != cudaSuccess)
        {
            nResult = GDAL_CUDA_ERR_KERNEL;
            goto cleanup;
        }
    }

    // Download result
    if (GDALCUDAMemcpyDtoH(pParams->pafGrid, d_grid, nGridBytes) != 0)
        nResult = GDAL_CUDA_ERR_DOWNLOAD;

cleanup:
    GDALCUDAFree(d_grid);
    GDALCUDAFree(d_pts);
    free(h_x);
    free(h_y);
    free(h_z);
    GDALCUDAStreamDestroy(hStream);

    return nResult;
}
