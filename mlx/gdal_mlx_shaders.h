/******************************************************************************
 *
 * Project:  GDAL MLX GPU Acceleration Plugin
 * Purpose:  Metal Shading Language (MSL) kernel sources embedded as C++
 *           string constants.  MLX's metal_kernel() accepts shader source
 *           as strings at runtime, so we embed them here.
 *
 *           IMPORTANT: MLX metal_kernel() requires BODY-ONLY source.
 *           The function signature is auto-generated from input_names /
 *           output_names.  Helper functions go in separate header strings
 *           passed via the `header` parameter.
 *
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#ifndef GDAL_MLX_SHADERS_H_INCLUDED
#define GDAL_MLX_SHADERS_H_INCLUDED

#include <string>

/* ====================================================================== */
/*                          Warp Shaders                                  */
/* ====================================================================== */

/************************************************************************/
/*                     kWarpBilinearF32                                  */
/************************************************************************/

/**
 * Bilinear (2x2) warp resampling kernel.
 *
 * One thread per destination pixel (1D grid).  Reads pre-computed
 * source coordinates from map_x / map_y and interpolates using
 * standard bilinear weighting.
 *
 * Inputs:  src, map_x, map_y, success, src_w, src_h, dst_w, dst_h
 * Outputs: out
 */
static const std::string kWarpBilinearF32 = R"(
    uint gid = thread_position_in_grid.x;

    const int n_dst = dst_w * dst_h;
    if (static_cast<int>(gid) >= n_dst)
        return;

    if (!success[gid])
    {
        out[gid] = 0.0f;
        return;
    }

    const float sx = map_x[gid];
    const float sy = map_y[gid];

    // Integer part and fractional part
    const float fx = floor(sx);
    const float fy = floor(sy);
    const float dx = sx - fx;
    const float dy = sy - fy;

    // Clamp base coordinates to valid source range
    const int x0 = clamp(static_cast<int>(fx),     0, src_w - 1);
    const int x1 = clamp(static_cast<int>(fx) + 1, 0, src_w - 1);
    const int y0 = clamp(static_cast<int>(fy),     0, src_h - 1);
    const int y1 = clamp(static_cast<int>(fy) + 1, 0, src_h - 1);

    // Fetch the 2x2 neighborhood
    const float v00 = src[y0 * src_w + x0];
    const float v10 = src[y0 * src_w + x1];
    const float v01 = src[y1 * src_w + x0];
    const float v11 = src[y1 * src_w + x1];

    // Bilinear blend
    const float top    = v00 + (v10 - v00) * dx;
    const float bottom = v01 + (v11 - v01) * dx;
    out[gid] = top + (bottom - top) * dy;
)";

/************************************************************************/
/*                       kWarpCubicF32                                   */
/************************************************************************/

/**
 * Keys cubic (Catmull-Rom, a = -1) warp resampling kernel.
 *
 * One thread per destination pixel (1D grid).  4x4 neighborhood
 * interpolation using the Keys cubic convolution weights.
 *
 * Inputs:  src, map_x, map_y, success, src_w, src_h, dst_w, dst_h
 * Outputs: out
 * Header:  kWarpCubicHeader (cubic_weight helper)
 */
static const std::string kWarpCubicHeader = R"(
/* Keys cubic weight function (a = -1, Catmull-Rom) */
inline float cubic_weight(float t)
{
    float at = fabs(t);
    if (at <= 1.0f)
        return (1.5f * at - 2.5f) * at * at + 1.0f;
    else if (at < 2.0f)
        return ((-0.5f * at + 2.5f) * at - 4.0f) * at + 2.0f;
    return 0.0f;
}
)";

static const std::string kWarpCubicF32 = R"(
    uint gid = thread_position_in_grid.x;

    const int n_dst = dst_w * dst_h;
    if (static_cast<int>(gid) >= n_dst)
        return;

    if (!success[gid])
    {
        out[gid] = 0.0f;
        return;
    }

    const float sx = map_x[gid];
    const float sy = map_y[gid];

    const float fx = floor(sx);
    const float fy = floor(sy);
    const float dx = sx - fx;
    const float dy = sy - fy;

    const int ix = static_cast<int>(fx);
    const int iy = static_cast<int>(fy);

    float accum = 0.0f;

    for (int jr = -1; jr <= 2; jr++)
    {
        const float wy = cubic_weight(dy - static_cast<float>(jr));
        const int py = clamp(iy + jr, 0, src_h - 1);

        for (int ir = -1; ir <= 2; ir++)
        {
            const float wx = cubic_weight(dx - static_cast<float>(ir));
            const int px = clamp(ix + ir, 0, src_w - 1);

            accum += wx * wy * src[py * src_w + px];
        }
    }

    out[gid] = accum;
)";

/************************************************************************/
/*                      kWarpLanczosF32                                  */
/************************************************************************/

/**
 * Lanczos-3 (6x6) warp resampling kernel.
 *
 * One thread per destination pixel (1D grid).  Uses the windowed sinc
 * function with a = 3.
 *
 * Inputs:  src, map_x, map_y, success, src_w, src_h, dst_w, dst_h
 * Outputs: out
 * Header:  kWarpLanczosHeader (sinc_val, lanczos_weight helpers)
 */
static const std::string kWarpLanczosHeader = R"(
constant float kPi = 3.14159265358979323846f;

/* sinc(x) = sin(pi*x) / (pi*x), sinc(0) = 1 */
inline float sinc_val(float x)
{
    if (fabs(x) < 1.0e-7f)
        return 1.0f;
    const float px = kPi * x;
    return sin(px) / px;
}

/* Lanczos window: sinc(x) * sinc(x/a), |x| < a */
inline float lanczos_weight(float x, float a)
{
    if (fabs(x) >= a)
        return 0.0f;
    return sinc_val(x) * sinc_val(x / a);
}
)";

static const std::string kWarpLanczosF32 = R"(
    uint gid = thread_position_in_grid.x;

    const int n_dst = dst_w * dst_h;
    if (static_cast<int>(gid) >= n_dst)
        return;

    if (!success[gid])
    {
        out[gid] = 0.0f;
        return;
    }

    const float sx = map_x[gid];
    const float sy = map_y[gid];

    const float fx = floor(sx);
    const float fy = floor(sy);
    const float dx = sx - fx;
    const float dy = sy - fy;

    const int ix = static_cast<int>(fx);
    const int iy = static_cast<int>(fy);

    const float a = 3.0f;   // Lanczos-3

    float accum = 0.0f;
    float wsum  = 0.0f;

    // 6x6 neighborhood: offsets -2 .. +3
    for (int jr = -2; jr <= 3; jr++)
    {
        const float wy = lanczos_weight(dy - static_cast<float>(jr), a);
        const int py = clamp(iy + jr, 0, src_h - 1);

        for (int ir = -2; ir <= 3; ir++)
        {
            const float wx = lanczos_weight(dx - static_cast<float>(ir), a);
            const int px = clamp(ix + ir, 0, src_w - 1);

            const float w = wx * wy;
            accum += w * src[py * src_w + px];
            wsum  += w;
        }
    }

    out[gid] = (wsum > 0.0f) ? accum / wsum : 0.0f;
)";

/* ====================================================================== */
/*                        Grid IDW Shader                                 */
/* ====================================================================== */

/************************************************************************/
/*                           kGridIDW                                    */
/************************************************************************/

/**
 * Inverse Distance Weighted interpolation kernel.
 *
 * One thread per grid node (1D grid).  Source points are loaded into
 * threadgroup memory in tiles of 256 for coalesced access.
 * Power = 2 (inverse distance squared).
 *
 * Mirrors GDALGridInverseDistanceToAPower2NoSmoothingNoSearchAVX()
 * in alg/gdalgridavx.cpp.
 *
 * Inputs:  pts_x, pts_y, pts_z, n_points, grid_w, grid_h,
 *          x_min, y_min, dx, dy
 * Outputs: out
 */
static const std::string kGridIDW = R"(
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;

    const int n_total = grid_w * grid_h;
    if (static_cast<int>(gid) >= n_total)
        return;

    const int ix = static_cast<int>(gid) % grid_w;
    const int iy = static_cast<int>(gid) / grid_w;

    const float gx = x_min + static_cast<float>(ix) * dx;
    const float gy = y_min + static_cast<float>(iy) * dy;
    const float epsilon = 1.0e-13f;

    float numer = 0.0f;
    float denom = 0.0f;
    bool exact_hit = false;
    float exact_z  = 0.0f;

    // Shared memory tile for cooperative loading
    threadgroup float s_x[256];
    threadgroup float s_y[256];
    threadgroup float s_z[256];

    for (uint tile_start = 0; tile_start < static_cast<uint>(n_points);
         tile_start += 256)
    {
        // Cooperative load into threadgroup memory
        const uint load_idx = tile_start + lid;
        if (load_idx < static_cast<uint>(n_points))
        {
            s_x[lid] = pts_x[load_idx];
            s_y[lid] = pts_y[load_idx];
            s_z[lid] = pts_z[load_idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tile_end = min(256u,
            static_cast<uint>(n_points) - tile_start);
        for (uint j = 0; j < tile_end && !exact_hit; j++)
        {
            const float rx = s_x[j] - gx;
            const float ry = s_y[j] - gy;
            const float r2 = rx * rx + ry * ry;

            if (r2 < epsilon)
            {
                exact_hit = true;
                exact_z   = s_z[j];
            }
            else
            {
                const float inv_r2 = 1.0f / r2;
                numer += inv_r2 * s_z[j];
                denom += inv_r2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (exact_hit)
        out[gid] = exact_z;
    else if (denom > 0.0f)
        out[gid] = numer / denom;
    else
        out[gid] = 0.0f;
)";

/* ====================================================================== */
/*                       DEM Stencil Shaders                              */
/* ====================================================================== */

/*
 * All DEM kernels use a 16x16 threadgroup with an 18x18 shared memory
 * tile (1-pixel halo) for the 3x3 stencil.  Horn's method is used to
 * compute the gradient.
 *
 * Mirrors the CPU implementation in apps/gdaldem_lib.cpp.
 */

/************************************************************************/
/*                        kDEMHillshade                                  */
/************************************************************************/

/**
 * Hillshade kernel.  Produces a shaded relief raster using Horn's method
 * gradient and the standard GDAL hillshade formula.
 *
 * Inputs:  src, width, height, cell_x, cell_y, z_factor,
 *          sin_alt, cos_alt_az_x, cos_alt_az_y
 * Outputs: out
 */
static const std::string kDEMHillshade = R"(
    // 18x18 shared tile: 16x16 center + 1-pixel halo on each side
    threadgroup float tile[18][18];

    const int gx = static_cast<int>(thread_position_in_grid.x);
    const int gy = static_cast<int>(thread_position_in_grid.y);
    const int tx = static_cast<int>(thread_position_in_threadgroup.x);
    const int ty = static_cast<int>(thread_position_in_threadgroup.y);

    // Shared memory indices (offset by 1 for halo)
    const int sx = tx + 1;
    const int sy = ty + 1;

    // Clamped global read helper
    auto clamp_load = [&](int x, int y) -> float {
        x = clamp(x, 0, width  - 1);
        y = clamp(y, 0, height - 1);
        return src[y * width + x];
    };

    // Load center pixel
    tile[sy][sx] = clamp_load(gx, gy);

    // Left / right halo
    if (tx == 0)
        tile[sy][0] = clamp_load(gx - 1, gy);
    if (tx == 15 || gx == width - 1)
        tile[sy][sx + 1] = clamp_load(gx + 1, gy);

    // Top / bottom halo
    if (ty == 0)
        tile[0][sx] = clamp_load(gx, gy - 1);
    if (ty == 15 || gy == height - 1)
        tile[sy + 1][sx] = clamp_load(gx, gy + 1);

    // Four corners
    if (tx == 0 && ty == 0)
        tile[0][0] = clamp_load(gx - 1, gy - 1);
    if ((tx == 15 || gx == width - 1) && ty == 0)
        tile[0][sx + 1] = clamp_load(gx + 1, gy - 1);
    if (tx == 0 && (ty == 15 || gy == height - 1))
        tile[sy + 1][0] = clamp_load(gx - 1, gy + 1);
    if ((tx == 15 || gx == width - 1) && (ty == 15 || gy == height - 1))
        tile[sy + 1][sx + 1] = clamp_load(gx + 1, gy + 1);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gx >= width || gy >= height)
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

    // Horn's method gradient
    const float dZdX = ((c + 2.0f * f + i) - (a + 2.0f * d + g))
                       / (8.0f * cell_x);
    const float dZdY = ((g + 2.0f * h + i) - (a + 2.0f * b + c))
                       / (8.0f * cell_y);

    const float grad_mag2 = dZdX * dZdX + dZdY * dZdY;
    const float slope_rad = atan(z_factor * sqrt(grad_mag2));

    // Hillshade formula
    float shade = sin_alt * cos(slope_rad)
                + (cos_alt_az_x * dZdX - cos_alt_az_y * dZdY)
                  * z_factor / sqrt(1.0f + z_factor * z_factor * grad_mag2);

    shade = max(0.0f, shade) * 254.0f + 1.0f;

    out[gy * width + gx] = shade;
)";

/************************************************************************/
/*                          kDEMSlope                                    */
/************************************************************************/

/**
 * Slope kernel.  Produces a slope raster in either degrees or percent.
 *
 * Inputs:  src, width, height, cell_x, cell_y, slope_format
 * Outputs: out
 */
static const std::string kDEMSlope = R"(
    threadgroup float tile[18][18];

    const int gx = static_cast<int>(thread_position_in_grid.x);
    const int gy = static_cast<int>(thread_position_in_grid.y);
    const int tx = static_cast<int>(thread_position_in_threadgroup.x);
    const int ty = static_cast<int>(thread_position_in_threadgroup.y);
    const int sx = tx + 1;
    const int sy = ty + 1;

    auto clamp_load = [&](int x, int y) -> float {
        x = clamp(x, 0, width  - 1);
        y = clamp(y, 0, height - 1);
        return src[y * width + x];
    };

    // Load center
    tile[sy][sx] = clamp_load(gx, gy);

    // Left / right halo
    if (tx == 0)
        tile[sy][0] = clamp_load(gx - 1, gy);
    if (tx == 15 || gx == width - 1)
        tile[sy][sx + 1] = clamp_load(gx + 1, gy);

    // Top / bottom halo
    if (ty == 0)
        tile[0][sx] = clamp_load(gx, gy - 1);
    if (ty == 15 || gy == height - 1)
        tile[sy + 1][sx] = clamp_load(gx, gy + 1);

    // Corners
    if (tx == 0 && ty == 0)
        tile[0][0] = clamp_load(gx - 1, gy - 1);
    if ((tx == 15 || gx == width - 1) && ty == 0)
        tile[0][sx + 1] = clamp_load(gx + 1, gy - 1);
    if (tx == 0 && (ty == 15 || gy == height - 1))
        tile[sy + 1][0] = clamp_load(gx - 1, gy + 1);
    if ((tx == 15 || gx == width - 1) && (ty == 15 || gy == height - 1))
        tile[sy + 1][sx + 1] = clamp_load(gx + 1, gy + 1);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gx >= width || gy >= height)
        return;

    const float a = tile[sy - 1][sx - 1];
    const float b = tile[sy - 1][sx];
    const float c = tile[sy - 1][sx + 1];
    const float d = tile[sy][sx - 1];
    const float f = tile[sy][sx + 1];
    const float g = tile[sy + 1][sx - 1];
    const float h = tile[sy + 1][sx];
    const float i = tile[sy + 1][sx + 1];

    // Horn's method gradient
    const float dZdX = ((c + 2.0f * f + i) - (a + 2.0f * d + g))
                       / (8.0f * cell_x);
    const float dZdY = ((g + 2.0f * h + i) - (a + 2.0f * b + c))
                       / (8.0f * cell_y);

    const float key = dZdX * dZdX + dZdY * dZdY;

    float result;
    if (slope_format == 1)
        result = atan(sqrt(key)) * (180.0f / 3.14159265358979323846f);
    else
        result = 100.0f * sqrt(key);

    out[gy * width + gx] = result;
)";

/************************************************************************/
/*                         kDEMAspect                                    */
/************************************************************************/

/**
 * Aspect kernel.  Produces an aspect raster in degrees.
 * Uses raw pixel differences (no cell size division) to match the
 * CPU GDALAspectAlg implementation.
 *
 * Inputs:  src, width, height, angle_as_azimuth, nodata
 * Outputs: out
 */
static const std::string kDEMAspect = R"(
    threadgroup float tile[18][18];

    const int gx = static_cast<int>(thread_position_in_grid.x);
    const int gy = static_cast<int>(thread_position_in_grid.y);
    const int tx = static_cast<int>(thread_position_in_threadgroup.x);
    const int ty = static_cast<int>(thread_position_in_threadgroup.y);
    const int sx = tx + 1;
    const int sy = ty + 1;

    auto clamp_load = [&](int x, int y) -> float {
        x = clamp(x, 0, width  - 1);
        y = clamp(y, 0, height - 1);
        return src[y * width + x];
    };

    // Load center
    tile[sy][sx] = clamp_load(gx, gy);

    // Left / right halo
    if (tx == 0)
        tile[sy][0] = clamp_load(gx - 1, gy);
    if (tx == 15 || gx == width - 1)
        tile[sy][sx + 1] = clamp_load(gx + 1, gy);

    // Top / bottom halo
    if (ty == 0)
        tile[0][sx] = clamp_load(gx, gy - 1);
    if (ty == 15 || gy == height - 1)
        tile[sy + 1][sx] = clamp_load(gx, gy + 1);

    // Corners
    if (tx == 0 && ty == 0)
        tile[0][0] = clamp_load(gx - 1, gy - 1);
    if ((tx == 15 || gx == width - 1) && ty == 0)
        tile[0][sx + 1] = clamp_load(gx + 1, gy - 1);
    if (tx == 0 && (ty == 15 || gy == height - 1))
        tile[sy + 1][0] = clamp_load(gx - 1, gy + 1);
    if ((tx == 15 || gx == width - 1) && (ty == 15 || gy == height - 1))
        tile[sy + 1][sx + 1] = clamp_load(gx + 1, gy + 1);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (gx >= width || gy >= height)
        return;

    const float a = tile[sy - 1][sx - 1];
    const float b = tile[sy - 1][sx];
    const float c = tile[sy - 1][sx + 1];
    const float d = tile[sy][sx - 1];
    const float f = tile[sy][sx + 1];
    const float g = tile[sy + 1][sx - 1];
    const float h = tile[sy + 1][sx];
    const float i = tile[sy + 1][sx + 1];

    // Aspect uses raw pixel differences (no cell size division),
    // matching the CPU GDALAspectAlg implementation.
    const float dZdX = (c + 2.0f * f + i) - (a + 2.0f * d + g);
    const float dZdY = (g + 2.0f * h + i) - (a + 2.0f * b + c);

    const float RAD2DEG = 180.0f / 3.14159265358979323846f;

    float aspect;
    if (dZdX == 0.0f && dZdY == 0.0f)
    {
        // Flat area -- use caller-specified nodata (typically -9999)
        aspect = nodata;
    }
    else
    {
        aspect = atan2(dZdY, -dZdX) * RAD2DEG;

        if (angle_as_azimuth)
        {
            // Convert from math convention to compass azimuth
            if (aspect > 90.0f)
                aspect = 450.0f - aspect;
            else
                aspect = 90.0f - aspect;
        }
        else
        {
            if (aspect < 0.0f)
                aspect += 360.0f;
        }

        if (aspect == 360.0f)
            aspect = 0.0f;
    }

    out[gy * width + gx] = aspect;
)";

#endif /* GDAL_MLX_SHADERS_H_INCLUDED */
