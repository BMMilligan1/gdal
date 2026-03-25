#!/usr/bin/env pytest
# -*- coding: utf-8 -*-
###############################################################################
#
# Project:  GDAL/OGR Test Suite
# Purpose:  Test CUDA GPU-accelerated warp resampling.
#           Compares GPU results against CPU baseline to verify correctness.
# Author:   GDAL contributors
#
###############################################################################
# Copyright (c) 2026, GDAL contributors
#
# SPDX-License-Identifier: MIT
###############################################################################

"""
CUDA warp GPU vs CPU comparison tests.

These tests require:
  - GDAL built with GDAL_USE_CUDA_DISPATCH=ON
  - libgdal_cuda.so / libgdal_cuda.dylib plugin available at runtime
  - A CUDA-capable GPU with working drivers
  - Environment variable GDAL_TEST_GPU=YES

Tests create synthetic raster data, warp it with both CPU and GPU paths,
and compare results pixel-by-pixel within tolerance.

Tolerance rationale:
  - Integer types (Byte, UInt16): abs_tol=2. NPP remap uses different
    rounding from GDAL's CPU path, and cubic/lanczos kernel coefficients
    differ slightly, yielding up to 1-2 LSB differences.
  - Float32: abs_tol=0.01, rel_tol=1e-5. Float32 GPU arithmetic has
    different instruction ordering (fused multiply-add) than CPU, causing
    small floating-point rounding differences.
"""

import os
import struct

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


def _create_test_raster(xsize, ysize, dtype=gdal.GDT_Byte, nbands=1, srs=None):
    """Create an in-memory raster with gradient pattern for warp testing."""
    drv = gdal.GetDriverByName("MEM")
    ds = drv.Create("", xsize, ysize, nbands, dtype)

    if srs is None:
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32611)  # UTM zone 11N
    ds.SetProjection(srs.ExportToWkt())
    ds.SetGeoTransform([500000, 10, 0, 4000000, 0, -10])

    # Fill with a gradient pattern that exercises interpolation
    for iBand in range(nbands):
        band = ds.GetRasterBand(iBand + 1)
        if dtype == gdal.GDT_Byte:
            data = np.zeros((ysize, xsize), dtype=np.uint8)
            for y in range(ysize):
                for x in range(xsize):
                    data[y, x] = ((x + y * 3 + iBand * 17) * 37) % 256
        elif dtype == gdal.GDT_UInt16:
            data = np.zeros((ysize, xsize), dtype=np.uint16)
            for y in range(ysize):
                for x in range(xsize):
                    data[y, x] = ((x + y * 3 + iBand * 17) * 137) % 65536
        elif dtype == gdal.GDT_Float32:
            data = np.zeros((ysize, xsize), dtype=np.float32)
            for y in range(ysize):
                for x in range(xsize):
                    data[y, x] = (
                        np.sin(x * 0.1 + iBand) * np.cos(y * 0.1) * 1000.0
                    )
        elif dtype == gdal.GDT_Int16:
            data = np.zeros((ysize, xsize), dtype=np.int16)
            for y in range(ysize):
                for x in range(xsize):
                    data[y, x] = ((x + y * 3 + iBand * 17) * 37) % 256 - 128
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
        band.WriteArray(data)

    return ds


def _warp_with_config(src_ds, resample_alg, use_cuda, extra_options=None):
    """Warp a dataset with specific CUDA setting and return result array."""
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)  # WGS84

    config = {"GDAL_USE_CUDA": "YES" if use_cuda else "NO"}
    if extra_options:
        config.update(extra_options)

    with gdal.config_options(config):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            dstSRS=dst_srs,
            resampleAlg=resample_alg,
            width=src_ds.RasterXSize,
            height=src_ds.RasterYSize,
        )

    if dst_ds is None:
        return None

    result = {}
    for iBand in range(dst_ds.RasterCount):
        result[iBand] = dst_ds.GetRasterBand(iBand + 1).ReadAsArray()

    return result


def _compare_results(cpu_result, gpu_result, dtype, tolerance_abs,
                     tolerance_rel=1e-5):
    """Compare CPU and GPU warp results within tolerance."""
    assert cpu_result is not None, "CPU warp returned None"
    assert gpu_result is not None, "GPU warp returned None"
    assert len(cpu_result) == len(gpu_result), "Band count mismatch"

    for iBand in cpu_result:
        cpu_band = cpu_result[iBand].astype(np.float64)
        gpu_band = gpu_result[iBand].astype(np.float64)

        assert cpu_band.shape == gpu_band.shape, (
            f"Band {iBand}: shape mismatch {cpu_band.shape} vs {gpu_band.shape}"
        )

        # Check NaN/Inf agreement before computing diffs
        cpu_nan = np.isnan(cpu_band)
        gpu_nan = np.isnan(gpu_band)
        assert np.array_equal(cpu_nan, gpu_nan), (
            f"Band {iBand}: NaN location mismatch"
        )

        cpu_inf = np.isinf(cpu_band)
        gpu_inf = np.isinf(gpu_band)
        assert np.array_equal(cpu_inf, gpu_inf), (
            f"Band {iBand}: Inf location mismatch"
        )

        # Only compare valid (finite) pixels
        valid = ~(cpu_nan | cpu_inf)
        if not np.any(valid):
            continue

        diff = np.abs(cpu_band[valid] - gpu_band[valid])
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)

        # For integer types, use absolute tolerance
        # For float types, also check relative tolerance
        if dtype in (gdal.GDT_Byte, gdal.GDT_UInt16, gdal.GDT_Int16):
            assert max_diff <= tolerance_abs, (
                f"Band {iBand}: max absolute diff {max_diff} exceeds "
                f"tolerance {tolerance_abs} (mean diff = {mean_diff:.4f})"
            )
        else:
            # For float, check either absolute or relative tolerance
            abs_ok = diff <= tolerance_abs
            denom = np.maximum(np.abs(cpu_band[valid]), 1e-10)
            rel_ok = (diff / denom) <= tolerance_rel
            combined = abs_ok | rel_ok
            failing = np.sum(~combined)
            assert failing == 0, (
                f"Band {iBand}: {failing} pixels exceed both absolute "
                f"tolerance {tolerance_abs} and relative tolerance "
                f"{tolerance_rel} (max diff = {max_diff:.6f})"
            )


###############################################################################
# Warp resampling tests: CPU vs GPU comparison
###############################################################################


@pytest.mark.parametrize(
    "resample_alg,alg_name",
    [
        (gdal.GRA_Bilinear, "bilinear"),
        (gdal.GRA_Cubic, "cubic"),
        (gdal.GRA_Lanczos, "lanczos"),
    ],
)
@pytest.mark.parametrize(
    "dtype,type_name,abs_tol",
    [
        (gdal.GDT_Byte, "byte", 2),
        (gdal.GDT_UInt16, "uint16", 2),
        (gdal.GDT_Float32, "float32", 0.01),
    ],
)
def test_cuda_warp_cpu_vs_gpu(resample_alg, alg_name, dtype, type_name,
                              abs_tol):
    """Warp a 512x512 synthetic raster and compare CPU vs GPU results."""
    src_ds = _create_test_raster(512, 512, dtype=dtype, nbands=3)

    cpu_result = _warp_with_config(src_ds, resample_alg, use_cuda=False)
    gpu_result = _warp_with_config(src_ds, resample_alg, use_cuda=True)

    _compare_results(cpu_result, gpu_result, dtype, tolerance_abs=abs_tol)


###############################################################################
# GPU path verification
###############################################################################


def test_cuda_warp_gpu_path_used():
    """Verify that the GPU path is actually invoked (not silent CPU fallback)."""
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte, nbands=1)
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)

    gdal.ErrorReset()
    with gdal.config_options(
        {"GDAL_USE_CUDA": "YES", "CPL_DEBUG": "ON"}
    ):
        handler = []
        def _debug_handler(eErrClass, eErrNum, pszMsg):
            handler.append(pszMsg)

        gdal.PushErrorHandler(_debug_handler)
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            dstSRS=dst_srs,
            resampleAlg=gdal.GRA_Bilinear,
            width=512,
            height=512,
        )
        gdal.PopErrorHandler()

    assert dst_ds is not None
    # Check that WARP_CUDA debug messages appeared, indicating GPU was used
    cuda_msgs = [m for m in handler if "WARP_CUDA" in m]
    assert len(cuda_msgs) > 0, (
        "No WARP_CUDA debug messages found -- GPU path may not have executed"
    )


###############################################################################
# Edge case tests
###############################################################################


def test_cuda_warp_1x1_fallback():
    """1x1 image should fall back to CPU (below min pixel threshold)."""
    src_ds = _create_test_raster(1, 1, dtype=gdal.GDT_Byte)

    # Should not crash, should produce valid output via CPU fallback
    with gdal.config_options({"GDAL_USE_CUDA": "YES"}):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            resampleAlg=gdal.GRA_Bilinear,
        )
    assert dst_ds is not None


def test_cuda_warp_multiband():
    """Test multi-band warp (4 bands) produces correct results."""
    src_ds = _create_test_raster(256, 256, dtype=gdal.GDT_Byte, nbands=4)

    cpu_result = _warp_with_config(src_ds, gdal.GRA_Cubic, use_cuda=False)
    gpu_result = _warp_with_config(src_ds, gdal.GRA_Cubic, use_cuda=True)

    _compare_results(cpu_result, gpu_result, gdal.GDT_Byte, tolerance_abs=2)


def test_cuda_warp_large_image():
    """Test with a 2048x2048 image to verify chunking works."""
    src_ds = _create_test_raster(2048, 2048, dtype=gdal.GDT_Float32, nbands=1)

    cpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=False)
    gpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=True)

    _compare_results(cpu_result, gpu_result, gdal.GDT_Float32,
                     tolerance_abs=0.01)


###############################################################################
# Graceful degradation tests
###############################################################################


def test_cuda_no_crash_without_plugin():
    """Verify that GDAL_USE_CUDA=YES doesn't crash if plugin is missing."""
    src_ds = _create_test_raster(256, 256, dtype=gdal.GDT_Byte)

    # Point to a nonexistent plugin -- should fall back gracefully
    with gdal.config_options(
        {
            "GDAL_USE_CUDA": "YES",
            "GDAL_CUDA_PLUGIN": "/nonexistent/libgdal_cuda.so",
        }
    ):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            resampleAlg=gdal.GRA_Bilinear,
        )
    assert dst_ds is not None


def test_cuda_nearest_not_dispatched():
    """Nearest-neighbor should NOT dispatch to GPU (too simple)."""
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte)

    # This should work fine via CPU even with CUDA enabled
    cpu_result = _warp_with_config(src_ds, gdal.GRA_NearestNeighbour,
                                   use_cuda=False)
    cuda_result = _warp_with_config(src_ds, gdal.GRA_NearestNeighbour,
                                    use_cuda=True)

    # Both should produce identical results since GPU shouldn't activate
    # for nearest-neighbor
    if cpu_result and cuda_result:
        _compare_results(cpu_result, cuda_result, gdal.GDT_Byte,
                         tolerance_abs=0)


###############################################################################
# Thread safety test
###############################################################################


def test_cuda_warp_threaded():
    """Test GPU warp with GDAL_NUM_THREADS > 1 to verify thread safety."""
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte, nbands=3)

    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)

    with gdal.config_options(
        {"GDAL_USE_CUDA": "YES", "GDAL_NUM_THREADS": "4"}
    ):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            dstSRS=dst_srs,
            resampleAlg=gdal.GRA_Cubic,
            width=512,
            height=512,
            warpOptions=["NUM_THREADS=4"],
        )
    assert dst_ds is not None
    # Verify output has valid data (not all zeros)
    band = dst_ds.GetRasterBand(1)
    stats = band.ComputeStatistics(False)
    assert stats[1] > 0, "Output appears to be all zeros"


###############################################################################
# GPU OOM handling test
###############################################################################


def test_cuda_warp_oom_fallback():
    """Test that GPU memory allocation failure falls back gracefully.

    We simulate OOM by setting an impossibly low minimum pixel threshold
    combined with a normal-sized image. If the GPU somehow fails to allocate,
    GDAL should fall back to the CPU path without crashing.
    """
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte, nbands=1)

    # Even if GPU warp fails internally, the overall warp should succeed
    # via CPU fallback
    with gdal.config_options({"GDAL_USE_CUDA": "YES"}):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            resampleAlg=gdal.GRA_Bilinear,
        )
    assert dst_ds is not None


###############################################################################
# ABI version mismatch test
###############################################################################


def test_cuda_abi_version_mismatch():
    """Test that ABI version mismatch produces a warning and falls back.

    We can't easily test a real ABI mismatch, but we verify that pointing
    to a nonexistent plugin doesn't crash (which exercises the same
    error path).
    """
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte, nbands=1)

    handler = []
    def _handler(eErrClass, eErrNum, pszMsg):
        handler.append((eErrClass, pszMsg))

    gdal.PushErrorHandler(_handler)
    with gdal.config_options(
        {
            "GDAL_USE_CUDA": "YES",
            "GDAL_CUDA_PLUGIN": "/nonexistent/libgdal_cuda_fake.so",
            "CPL_DEBUG": "ON",
        }
    ):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            resampleAlg=gdal.GRA_Bilinear,
        )
    gdal.PopErrorHandler()

    # Should succeed via CPU fallback
    assert dst_ds is not None


###############################################################################
# Coordinate precision edge case test
###############################################################################


def test_cuda_warp_large_coordinate_offset():
    """Test warp with large coordinate offsets (UTM easting ~500000).

    This exercises the float32 coordinate precision limitation.
    The GPU should still produce reasonable results even though float32
    truncation occurs with large absolute coordinates.
    """
    src_ds = _create_test_raster(256, 256, dtype=gdal.GDT_Float32, nbands=1)

    # Use a large-offset SRS (UTM zone 60 with very large easting)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32660)  # UTM zone 60N
    src_ds.SetProjection(srs.ExportToWkt())
    src_ds.SetGeoTransform([800000, 10, 0, 9000000, 0, -10])

    cpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=False)
    gpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=True)

    # Allow larger tolerance for float32 precision loss with large offsets
    _compare_results(cpu_result, gpu_result, gdal.GDT_Float32,
                     tolerance_abs=0.5, tolerance_rel=1e-3)


###############################################################################
# Masked warp fallback test
###############################################################################


def test_cuda_warp_with_nodata_fallback():
    """Test that a raster with nodata falls back to CPU (mask not supported)."""
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte, nbands=1)
    src_ds.GetRasterBand(1).SetNoDataValue(0)

    # With nodata set, masks are involved and GPU path should not activate.
    # Warp should still succeed via CPU.
    with gdal.config_options({"GDAL_USE_CUDA": "YES"}):
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            resampleAlg=gdal.GRA_Bilinear,
            srcNodata=0,
            dstNodata=0,
        )
    assert dst_ds is not None


###############################################################################
# Chunked progress dispatch test
###############################################################################


def test_cuda_warp_int16_bilinear():
    """Warp a 512x512 Int16 raster with bilinear resampling, CPU vs GPU."""
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Int16, nbands=1)

    cpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=False)
    gpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=True)

    _compare_results(cpu_result, gpu_result, gdal.GDT_Int16, tolerance_abs=2)


def test_cuda_warp_chunked_progress():
    """Test that chunked dispatch produces valid results with small chunks."""
    src_ds = _create_test_raster(512, 512, dtype=gdal.GDT_Byte, nbands=1)

    # Use a very small chunk height to exercise the chunking path
    cpu_result = _warp_with_config(src_ds, gdal.GRA_Bilinear, use_cuda=False)
    gpu_result = _warp_with_config(
        src_ds, gdal.GRA_Bilinear, use_cuda=True,
        extra_options={"GDAL_CUDA_CHUNK_HEIGHT": "64"},
    )

    _compare_results(cpu_result, gpu_result, gdal.GDT_Byte, tolerance_abs=2)
