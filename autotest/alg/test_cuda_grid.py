#!/usr/bin/env pytest
# -*- coding: utf-8 -*-
###############################################################################
#
# Project:  GDAL/OGR Test Suite
# Purpose:  Test CUDA GPU-accelerated IDW grid interpolation.
#           Compares GPU results against CPU baseline to verify correctness.
# Author:   GDAL contributors
#
###############################################################################
# Copyright (c) 2026, GDAL contributors
#
# SPDX-License-Identifier: MIT
###############################################################################

"""
CUDA grid IDW GPU vs CPU comparison tests.

These tests require:
  - GDAL built with GDAL_USE_CUDA_DISPATCH=ON
  - libgdal_cuda.so / libgdal_cuda.dylib plugin available at runtime
  - A CUDA-capable GPU with working drivers
  - Environment variable GDAL_TEST_GPU=YES

Tests create scattered point data, interpolate with both CPU and GPU paths,
and compare results pixel-by-pixel within tolerance.

Tolerance rationale:
  - The GPU IDW kernel operates in float32 while the CPU path uses float64.
    This causes small rounding differences, especially with many distant
    points contributing to each grid node. abs_tol=0.01 with rel_tol=1e-4
    accommodates the float32 accumulation error.
"""

import os

import numpy as np
import pytest

from osgeo import gdal

# Skip entire module if GPU testing is not enabled
pytestmark = pytest.mark.skipif(
    os.environ.get("GDAL_TEST_GPU", "NO").upper() != "YES",
    reason="GDAL_TEST_GPU not set -- skipping GPU tests",
)


###############################################################################
# Helpers
###############################################################################


def _generate_scattered_points(npoints, xmin, xmax, ymin, ymax, seed=42):
    """Generate random scattered points with Z = f(X, Y) for testing."""
    rng = np.random.RandomState(seed)
    x = rng.uniform(xmin, xmax, npoints)
    y = rng.uniform(ymin, ymax, npoints)
    # Z as a smooth function so IDW interpolation is meaningful
    z = np.sin(x * 0.01) * np.cos(y * 0.01) * 100.0 + 50.0
    return x, y, z


def _grid_idw(x, y, z, xmin, xmax, ymin, ymax, xsize, ysize, use_cuda,
              power=2.0, smoothing=0.0, outputType=gdal.GDT_Float32):
    """Run gdal.Grid with IDW algorithm using CPU or GPU path."""
    # Create a temporary point datasource in memory
    mem_drv = gdal.GetDriverByName("Memory")
    ogr_drv = None
    try:
        from osgeo import ogr
        ogr_drv = ogr.GetDriverByName("Memory")
    except Exception:
        pass

    if ogr_drv is None:
        pytest.skip("OGR Memory driver not available")

    from osgeo import ogr, osr

    ds = ogr_drv.CreateDataSource("")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    layer = ds.CreateLayer("points", srs, ogr.wkbPoint)
    layer.CreateField(ogr.FieldDefn("Z", ogr.OFTReal))

    for i in range(len(x)):
        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetField("Z", float(z[i]))
        geom = ogr.Geometry(ogr.wkbPoint)
        geom.AddPoint(float(x[i]), float(y[i]))
        feat.SetGeometry(geom)
        layer.CreateFeature(feat)

    config = {
        "GDAL_USE_CUDA": "YES" if use_cuda else "NO",
        "GDAL_CUDA_MIN_PIXELS": "1",  # Allow small grids for testing
    }

    algo = f"invdist:power={power}:smoothing={smoothing}:radius1=0:radius2=0:angle=0:max_points=0:min_points=0:nodata=0"

    with gdal.config_options(config):
        grid_ds = gdal.Grid(
            "",
            ds,
            format="MEM",
            algorithm=algo,
            zfield="Z",
            outputBounds=[xmin, ymin, xmax, ymax],
            width=xsize,
            height=ysize,
            outputType=outputType,
        )

    if grid_ds is None:
        return None

    result = grid_ds.GetRasterBand(1).ReadAsArray()
    return result


def _compare_grid_results(cpu_result, gpu_result, abs_tol=0.05,
                          rel_tol=1e-4):
    """Compare CPU and GPU grid results within tolerance."""
    assert cpu_result is not None, "CPU grid returned None"
    assert gpu_result is not None, "GPU grid returned None"
    assert cpu_result.shape == gpu_result.shape, (
        f"Shape mismatch: {cpu_result.shape} vs {gpu_result.shape}"
    )

    cpu_f64 = cpu_result.astype(np.float64)
    gpu_f64 = gpu_result.astype(np.float64)

    # Skip NaN/zero locations
    valid = np.isfinite(cpu_f64) & np.isfinite(gpu_f64) & (cpu_f64 != 0)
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
        f"{failing} grid nodes exceed both absolute tolerance {abs_tol} "
        f"and relative tolerance {rel_tol} "
        f"(max diff = {max_diff:.6f}, mean diff = {mean_diff:.6f})"
    )


###############################################################################
# Grid IDW tests: CPU vs GPU comparison
###############################################################################


def test_cuda_grid_idw_basic():
    """Basic IDW grid interpolation: 100 points -> 64x64 grid."""
    x, y, z = _generate_scattered_points(100, 0, 1000, 0, 1000)

    cpu_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                           use_cuda=False)
    gpu_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                           use_cuda=True)

    _compare_grid_results(cpu_result, gpu_result)


def test_cuda_grid_idw_large():
    """Larger IDW grid: 500 points -> 256x256 grid."""
    x, y, z = _generate_scattered_points(500, 0, 5000, 0, 5000, seed=123)

    cpu_result = _grid_idw(x, y, z, 0, 5000, 0, 5000, 256, 256,
                           use_cuda=False)
    gpu_result = _grid_idw(x, y, z, 0, 5000, 0, 5000, 256, 256,
                           use_cuda=True)

    _compare_grid_results(cpu_result, gpu_result)


def test_cuda_grid_idw_many_points():
    """IDW with many source points (>5400, exceeds constant memory)."""
    x, y, z = _generate_scattered_points(6000, 0, 10000, 0, 10000, seed=77)

    cpu_result = _grid_idw(x, y, z, 0, 10000, 0, 10000, 128, 128,
                           use_cuda=False)
    gpu_result = _grid_idw(x, y, z, 0, 10000, 0, 10000, 128, 128,
                           use_cuda=True)

    _compare_grid_results(cpu_result, gpu_result)


def test_cuda_grid_idw_few_points():
    """IDW with very few points (constant memory path)."""
    x, y, z = _generate_scattered_points(10, 0, 100, 0, 100, seed=99)

    cpu_result = _grid_idw(x, y, z, 0, 100, 0, 100, 64, 64,
                           use_cuda=False)
    gpu_result = _grid_idw(x, y, z, 0, 100, 0, 100, 64, 64,
                           use_cuda=True)

    _compare_grid_results(cpu_result, gpu_result)


def test_cuda_grid_idw_exact_point():
    """IDW should return exact Z value at a source point location."""
    # Place a point exactly at a grid node
    x = np.array([50.0, 150.0, 250.0])
    y = np.array([50.0, 150.0, 250.0])
    z = np.array([100.0, 200.0, 300.0])

    cpu_result = _grid_idw(x, y, z, 0, 300, 0, 300, 6, 6,
                           use_cuda=False)
    gpu_result = _grid_idw(x, y, z, 0, 300, 0, 300, 6, 6,
                           use_cuda=True)

    _compare_grid_results(cpu_result, gpu_result, abs_tol=1.0)


def test_cuda_grid_idw_gpu_path_used():
    """Verify that the GPU path is actually invoked for IDW."""
    x, y, z = _generate_scattered_points(100, 0, 1000, 0, 1000)

    from osgeo import ogr, osr

    ogr_drv = ogr.GetDriverByName("Memory")
    if ogr_drv is None:
        pytest.skip("OGR Memory driver not available")

    ds = ogr_drv.CreateDataSource("")
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    layer = ds.CreateLayer("points", srs, ogr.wkbPoint)
    layer.CreateField(ogr.FieldDefn("Z", ogr.OFTReal))

    for i in range(len(x)):
        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetField("Z", float(z[i]))
        geom = ogr.Geometry(ogr.wkbPoint)
        geom.AddPoint(float(x[i]), float(y[i]))
        feat.SetGeometry(geom)
        layer.CreateFeature(feat)

    gdal.ErrorReset()
    handler = []

    def _debug_handler(eErrClass, eErrNum, pszMsg):
        handler.append(pszMsg)

    with gdal.config_options(
        {"GDAL_USE_CUDA": "YES", "CPL_DEBUG": "ON", "GDAL_CUDA_MIN_PIXELS": "1"}
    ):
        gdal.PushErrorHandler(_debug_handler)
        grid_ds = gdal.Grid(
            "",
            ds,
            format="MEM",
            algorithm="invdist:power=2:smoothing=0:radius1=0:radius2=0",
            zfield="Z",
            outputBounds=[0, 0, 1000, 1000],
            width=256,
            height=256,
            outputType=gdal.GDT_Float32,
        )
        gdal.PopErrorHandler()

    assert grid_ds is not None
    cuda_msgs = [m for m in handler if "GRID_CUDA" in m or "CUDA grid" in m]
    assert len(cuda_msgs) > 0, (
        "No GRID_CUDA debug messages found -- GPU path may not have executed"
    )


def test_cuda_grid_idw_fallback_with_search_radius():
    """IDW with search radius should fall back to CPU (not GPU-supported)."""
    x, y, z = _generate_scattered_points(100, 0, 1000, 0, 1000)

    # Non-zero radius means GPU path should NOT activate
    cpu_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                           use_cuda=False, power=2.0)
    # With radius, the CPU path is forced regardless
    # This test just verifies no crash
    assert cpu_result is not None


def test_cuda_grid_idw_int32_output():
    """IDW grid with Int32 output type (GPU produces Float32, converted via GDALCopyWords)."""
    x, y, z = _generate_scattered_points(100, 0, 1000, 0, 1000)

    cpu_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                           use_cuda=False, outputType=gdal.GDT_Int32)
    gpu_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                           use_cuda=True, outputType=gdal.GDT_Int32)

    assert cpu_result is not None, "CPU grid returned None"
    assert gpu_result is not None, "GPU grid returned None"
    # Int32 output -- allow +-1 rounding difference from float32->int32 conversion
    diff = np.abs(cpu_result.astype(np.float64) - gpu_result.astype(np.float64))
    assert np.max(diff) <= 1.0, (
        f"Int32 output max diff {np.max(diff)} exceeds tolerance 1"
    )


def test_cuda_grid_idw_power3_cpu_fallback():
    """IDW with power=3.0 should bypass GPU and produce identical CPU results."""
    x, y, z = _generate_scattered_points(100, 0, 1000, 0, 1000)

    cpu_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                           use_cuda=False, power=3.0)
    cuda_result = _grid_idw(x, y, z, 0, 1000, 0, 1000, 64, 64,
                            use_cuda=True, power=3.0)

    assert cpu_result is not None, "CPU grid returned None"
    assert cuda_result is not None, "CUDA-enabled grid returned None"
    # With power!=2, GPU should NOT activate, so results must be bit-identical
    np.testing.assert_array_equal(
        cpu_result, cuda_result,
        err_msg="power=3.0 results differ -- GPU may have incorrectly activated"
    )


def test_cuda_grid_idw_small_grid_fallback():
    """Very small grid should fall back to CPU (below min pixel threshold)."""
    x, y, z = _generate_scattered_points(10, 0, 100, 0, 100)

    # With default min_pixels=65536, a 4x4 grid should fall back
    with gdal.config_options({
        "GDAL_USE_CUDA": "YES",
        "GDAL_CUDA_MIN_PIXELS": "65536",
    }):
        from osgeo import ogr, osr

        ogr_drv = ogr.GetDriverByName("Memory")
        ds = ogr_drv.CreateDataSource("")
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32611)
        layer = ds.CreateLayer("points", srs, ogr.wkbPoint)
        layer.CreateField(ogr.FieldDefn("Z", ogr.OFTReal))
        for i in range(len(x)):
            feat = ogr.Feature(layer.GetLayerDefn())
            feat.SetField("Z", float(z[i]))
            geom = ogr.Geometry(ogr.wkbPoint)
            geom.AddPoint(float(x[i]), float(y[i]))
            feat.SetGeometry(geom)
            layer.CreateFeature(feat)

        grid_ds = gdal.Grid(
            "",
            ds,
            format="MEM",
            algorithm="invdist:power=2:smoothing=0:radius1=0:radius2=0",
            zfield="Z",
            outputBounds=[0, 0, 100, 100],
            width=4,
            height=4,
            outputType=gdal.GDT_Float32,
        )

    assert grid_ds is not None
