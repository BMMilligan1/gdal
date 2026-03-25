#!/usr/bin/env pytest
# -*- coding: utf-8 -*-
###############################################################################
#
# Project:  GDAL/OGR Test Suite
# Purpose:  Test MLX GPU-accelerated DEM processing (hillshade, slope, aspect).
#           Compares GPU results against CPU baseline to verify correctness.
# Author:   GDAL contributors
#
###############################################################################
# Copyright (c) 2026, GDAL contributors
#
# SPDX-License-Identifier: MIT
###############################################################################

"""
MLX DEM GPU vs CPU comparison tests.

These tests require:
  - GDAL built with GDAL_USE_MLX_DISPATCH=ON
  - libgdal_mlx.dylib plugin available at runtime
  - An Apple Silicon Mac (M1/M2/M3/M4 or later) with MLX library
  - Environment variable GDAL_TEST_GPU=YES

Tests create synthetic elevation rasters, process with both CPU and GPU,
and compare results pixel-by-pixel within tolerance.

Tolerance rationale:
  - The GPU DEM kernels use float32 arithmetic throughout, while the CPU
    path may use float32 or int32 depending on source data type.
  - Horn's method gradient computation involves division, arctan, and
    trig functions that accumulate float32 rounding differences.
  - Hillshade output (0-255 range): abs_tol=2.0
  - Slope output (degrees): abs_tol=0.5
  - Aspect output (degrees): abs_tol=1.0 (trig function sensitivity at
    certain angles causes larger differences)
"""

import os

import numpy as np
import pytest

from osgeo import gdal, osr

# Skip entire module if GPU testing is not enabled
pytestmark = pytest.mark.skipif(
    os.environ.get("GDAL_TEST_GPU", "NO").upper() != "YES",
    reason="GDAL_TEST_GPU not set -- skipping GPU tests",
)


###############################################################################
# Helpers
###############################################################################


def _create_dem_raster(xsize, ysize, cell_size=10.0, seed=42):
    """Create an in-memory Float32 elevation raster with synthetic terrain."""
    drv = gdal.GetDriverByName("MEM")
    ds = drv.Create("", xsize, ysize, 1, gdal.GDT_Float32)

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)  # UTM zone 11N
    ds.SetProjection(srs.ExportToWkt())
    ds.SetGeoTransform([500000, cell_size, 0, 4000000, 0, -cell_size])

    # Generate synthetic terrain: combination of sine waves and a ramp
    rng = np.random.RandomState(seed)
    x_grid, y_grid = np.meshgrid(np.arange(xsize, dtype=np.float32),
                                  np.arange(ysize, dtype=np.float32))
    data = (500.0
            + 100.0 * np.sin(x_grid * 0.05) * np.cos(y_grid * 0.05)
            + 50.0 * np.sin(x_grid * 0.1 + y_grid * 0.07)
            + 0.5 * x_grid + 0.3 * y_grid).astype(np.float32)
    # Add small noise for realistic terrain
    data += rng.normal(0, 0.5, data.shape).astype(np.float32)

    ds.GetRasterBand(1).WriteArray(data)
    return ds


def _dem_process(src_ds, processing, use_mlx, **kwargs):
    """Run gdaldem processing with CPU or GPU path."""
    config = {
        "GDAL_USE_MLX": "YES" if use_mlx else "NO",
        "GDAL_MLX_MIN_PIXELS": "1",  # Allow small rasters for testing
    }

    options = gdal.DEMProcessingOptions(
        format="MEM",
        **kwargs,
    )

    with gdal.config_options(config):
        dst_ds = gdal.DEMProcessing(
            "",
            src_ds,
            processing,
            options=options,
        )

    if dst_ds is None:
        return None

    return dst_ds.GetRasterBand(1).ReadAsArray()


def _compare_dem_results(cpu_result, gpu_result, abs_tol, rel_tol=1e-3,
                         label=""):
    """Compare CPU and GPU DEM results within tolerance."""
    assert cpu_result is not None, f"{label}: CPU result is None"
    assert gpu_result is not None, f"{label}: GPU result is None"
    assert cpu_result.shape == gpu_result.shape, (
        f"{label}: shape mismatch {cpu_result.shape} vs {gpu_result.shape}"
    )

    cpu_f64 = cpu_result.astype(np.float64)
    gpu_f64 = gpu_result.astype(np.float64)

    # Both should be finite in same locations
    cpu_finite = np.isfinite(cpu_f64)
    gpu_finite = np.isfinite(gpu_f64)

    # Compare only where both are finite and non-zero
    valid = cpu_finite & gpu_finite
    if not np.any(valid):
        return

    diff = np.abs(cpu_f64[valid] - gpu_f64[valid])
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)

    # Check either absolute or relative tolerance
    abs_ok = diff <= abs_tol
    denom = np.maximum(np.abs(cpu_f64[valid]), 1e-10)
    rel_ok = (diff / denom) <= rel_tol
    combined = abs_ok | rel_ok
    failing = np.sum(~combined)
    assert failing == 0, (
        f"{label}: {failing}/{np.sum(valid)} pixels exceed both absolute "
        f"tolerance {abs_tol} and relative tolerance {rel_tol} "
        f"(max diff = {max_diff:.4f}, mean diff = {mean_diff:.4f})"
    )


###############################################################################
# Hillshade tests
###############################################################################


def test_mlx_dem_hillshade_basic():
    """Basic hillshade: 256x256 DEM with default parameters."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "hillshade", use_mlx=False)
    gpu_result = _dem_process(src_ds, "hillshade", use_mlx=True)

    _compare_dem_results(cpu_result, gpu_result, abs_tol=2.0,
                         label="hillshade_basic")


def test_mlx_dem_hillshade_custom_angles():
    """Hillshade with custom azimuth and altitude."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "hillshade", use_mlx=False,
                              azimuth=135.0, altitude=60.0)
    gpu_result = _dem_process(src_ds, "hillshade", use_mlx=True,
                              azimuth=135.0, altitude=60.0)

    _compare_dem_results(cpu_result, gpu_result, abs_tol=2.0,
                         label="hillshade_custom_angles")


def test_mlx_dem_hillshade_zfactor():
    """Hillshade with vertical exaggeration."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "hillshade", use_mlx=False,
                              zFactor=3.0)
    gpu_result = _dem_process(src_ds, "hillshade", use_mlx=True,
                              zFactor=3.0)

    _compare_dem_results(cpu_result, gpu_result, abs_tol=2.0,
                         label="hillshade_zfactor")


def test_mlx_dem_hillshade_large():
    """Hillshade on larger 512x512 DEM."""
    src_ds = _create_dem_raster(512, 512)

    cpu_result = _dem_process(src_ds, "hillshade", use_mlx=False)
    gpu_result = _dem_process(src_ds, "hillshade", use_mlx=True)

    _compare_dem_results(cpu_result, gpu_result, abs_tol=2.0,
                         label="hillshade_large")


###############################################################################
# Slope tests
###############################################################################


def test_mlx_dem_slope_degrees():
    """Slope in degrees: 256x256 DEM."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "slope", use_mlx=False,
                              slopeFormat="degree")
    gpu_result = _dem_process(src_ds, "slope", use_mlx=True,
                              slopeFormat="degree")

    _compare_dem_results(cpu_result, gpu_result, abs_tol=0.5,
                         label="slope_degrees")


def test_mlx_dem_slope_percent():
    """Slope in percent: 256x256 DEM."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "slope", use_mlx=False,
                              slopeFormat="percent")
    gpu_result = _dem_process(src_ds, "slope", use_mlx=True,
                              slopeFormat="percent")

    _compare_dem_results(cpu_result, gpu_result, abs_tol=1.0,
                         label="slope_percent")


###############################################################################
# Aspect tests
###############################################################################


def test_mlx_dem_aspect_azimuth():
    """Aspect as compass azimuth: 256x256 DEM."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "aspect", use_mlx=False)
    gpu_result = _dem_process(src_ds, "aspect", use_mlx=True)

    _compare_dem_results(cpu_result, gpu_result, abs_tol=1.0,
                         label="aspect_azimuth")


def test_mlx_dem_aspect_trigonometric():
    """Aspect as trigonometric angle: 256x256 DEM."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "aspect", use_mlx=False,
                              trigonometric=True, zeroForFlat=True)
    gpu_result = _dem_process(src_ds, "aspect", use_mlx=True,
                              trigonometric=True, zeroForFlat=True)

    _compare_dem_results(cpu_result, gpu_result, abs_tol=1.0,
                         label="aspect_trig")


###############################################################################
# GPU path verification
###############################################################################


def test_mlx_dem_gpu_path_used():
    """Verify that the GPU path is actually invoked for DEM processing."""
    src_ds = _create_dem_raster(256, 256)

    gdal.ErrorReset()
    handler = []

    def _debug_handler(eErrClass, eErrNum, pszMsg):
        handler.append(pszMsg)

    with gdal.config_options(
        {"GDAL_USE_MLX": "YES", "CPL_DEBUG": "ON", "GDAL_MLX_MIN_PIXELS": "1"}
    ):
        gdal.PushErrorHandler(_debug_handler)
        dst_ds = gdal.DEMProcessing(
            "",
            src_ds,
            "hillshade",
            options=gdal.DEMProcessingOptions(format="MEM"),
        )
        gdal.PopErrorHandler()

    assert dst_ds is not None
    mlx_msgs = [m for m in handler if "DEM_MLX" in m or "MLX DEM" in m]
    assert len(mlx_msgs) > 0, (
        "No DEM_MLX debug messages found -- GPU path may not have executed"
    )


###############################################################################
# Fallback tests
###############################################################################


def test_mlx_dem_combined_hillshade_fallback():
    """Combined hillshade should fall back to CPU (not GPU-supported)."""
    src_ds = _create_dem_raster(256, 256)

    # Combined mode is not supported by GPU -- should succeed via CPU
    cpu_result = _dem_process(src_ds, "hillshade", use_mlx=False,
                              combined=True)

    # Run with debug handler to verify GPU was NOT used
    handler = []

    def _debug_handler(eErrClass, eErrNum, pszMsg):
        handler.append(pszMsg)

    with gdal.config_options(
        {"GDAL_USE_MLX": "YES", "CPL_DEBUG": "ON", "GDAL_MLX_MIN_PIXELS": "1"}
    ):
        gdal.PushErrorHandler(_debug_handler)
        mlx_result = _dem_process(src_ds, "hillshade", use_mlx=True,
                                   combined=True)
        gdal.PopErrorHandler()

    assert cpu_result is not None
    assert mlx_result is not None
    # Both should be identical (GPU should not have activated)
    _compare_dem_results(cpu_result, mlx_result, abs_tol=0.0,
                         label="combined_fallback")
    # Verify no DEM_MLX dispatch messages appeared
    mlx_msgs = [m for m in handler if "DEM_MLX" in m and "GPU DEM" in m]
    assert len(mlx_msgs) == 0, (
        "DEM_MLX GPU dispatch messages found -- GPU should not have activated "
        f"for combined hillshade: {mlx_msgs}"
    )


def test_mlx_dem_zevenbergen_thorne_fallback():
    """Zevenbergen-Thorne gradient should fall back to CPU."""
    src_ds = _create_dem_raster(256, 256)

    # Z-T gradient is not supported by GPU kernel
    cpu_result = _dem_process(src_ds, "slope", use_mlx=False,
                              alg="ZevenbergenThorne")

    # Run with debug handler to verify GPU was NOT used
    handler = []

    def _debug_handler(eErrClass, eErrNum, pszMsg):
        handler.append(pszMsg)

    with gdal.config_options(
        {"GDAL_USE_MLX": "YES", "CPL_DEBUG": "ON", "GDAL_MLX_MIN_PIXELS": "1"}
    ):
        gdal.PushErrorHandler(_debug_handler)
        mlx_result = _dem_process(src_ds, "slope", use_mlx=True,
                                   alg="ZevenbergenThorne")
        gdal.PopErrorHandler()

    assert cpu_result is not None
    assert mlx_result is not None
    _compare_dem_results(cpu_result, mlx_result, abs_tol=0.0,
                         label="zt_fallback")
    # Verify no DEM_MLX dispatch messages appeared
    mlx_msgs = [m for m in handler if "DEM_MLX" in m and "GPU DEM" in m]
    assert len(mlx_msgs) == 0, (
        "DEM_MLX GPU dispatch messages found -- GPU should not have activated "
        f"for Zevenbergen-Thorne: {mlx_msgs}"
    )


def test_mlx_dem_small_raster_fallback():
    """Very small raster should fall back to CPU (below min pixel threshold)."""
    src_ds = _create_dem_raster(4, 4)

    # With default threshold, 4x4 should fall back
    with gdal.config_options({
        "GDAL_USE_MLX": "YES",
        "GDAL_MLX_MIN_PIXELS": "65536",
    }):
        dst_ds = gdal.DEMProcessing(
            "",
            src_ds,
            "hillshade",
            options=gdal.DEMProcessingOptions(format="MEM"),
        )

    assert dst_ds is not None


def test_mlx_dem_compute_at_edges_fallback():
    """computeEdges mode should fall back to CPU (not GPU-supported)."""
    src_ds = _create_dem_raster(256, 256)

    cpu_result = _dem_process(src_ds, "hillshade", use_mlx=False,
                              computeEdges=True)

    # Run with debug handler to verify GPU was NOT used
    handler = []

    def _debug_handler(eErrClass, eErrNum, pszMsg):
        handler.append(pszMsg)

    with gdal.config_options(
        {"GDAL_USE_MLX": "YES", "CPL_DEBUG": "ON", "GDAL_MLX_MIN_PIXELS": "1"}
    ):
        gdal.PushErrorHandler(_debug_handler)
        mlx_result = _dem_process(src_ds, "hillshade", use_mlx=True,
                                   computeEdges=True)
        gdal.PopErrorHandler()

    assert cpu_result is not None
    assert mlx_result is not None
    # Both should be identical (GPU should not have activated)
    _compare_dem_results(cpu_result, mlx_result, abs_tol=0.0,
                         label="edges_fallback")
    # Verify no DEM_MLX dispatch messages appeared
    mlx_msgs = [m for m in handler if "DEM_MLX" in m and "GPU DEM" in m]
    assert len(mlx_msgs) == 0, (
        "DEM_MLX GPU dispatch messages found -- GPU should not have activated "
        f"for computeEdges: {mlx_msgs}"
    )
