# SPDX-License-Identifier: MIT
# Copyright (c) 2026, GDAL contributors
#
# Performance benchmark: MLX GPU warp vs CPU warp.
#
# Usage:
#   python perftests/mlx_warp_bench.py
#
# Requires:
#   - GDAL built with GDAL_USE_MLX_DISPATCH=ON
#   - libgdal_mlx.dylib plugin
#   - Apple Silicon Mac (M1/M2/M3/M4 or later) with MLX library
#
# Output: CSV-formatted timing results to stdout.

import csv
import statistics
import sys
import time

import numpy as np

from osgeo import gdal, osr


def create_test_raster(xsize, ysize, dtype=gdal.GDT_Byte, nbands=1):
    """Create in-memory raster with random data."""
    drv = gdal.GetDriverByName("MEM")
    ds = drv.Create("", xsize, ysize, nbands, dtype)

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32611)
    ds.SetProjection(srs.ExportToWkt())
    ds.SetGeoTransform([500000, 10, 0, 4000000, 0, -10])

    np.random.seed(42)
    for iBand in range(nbands):
        band = ds.GetRasterBand(iBand + 1)
        if dtype == gdal.GDT_Byte:
            data = np.random.randint(0, 256, (ysize, xsize), dtype=np.uint8)
        elif dtype == gdal.GDT_UInt16:
            data = np.random.randint(0, 65536, (ysize, xsize), dtype=np.uint16)
        elif dtype == gdal.GDT_Float32:
            data = np.random.randn(ysize, xsize).astype(np.float32) * 1000.0
        else:
            raise ValueError(f"Unsupported dtype {dtype}")
        band.WriteArray(data)

    return ds


def verify_gpu_path(src_ds, resample_alg):
    """Verify that the GPU path is actually taken by checking debug messages."""
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)

    debug_msgs = []

    def _handler(eErrClass, eErrNum, pszMsg):
        debug_msgs.append(pszMsg)

    gdal.SetConfigOption("GDAL_USE_MLX", "YES")
    gdal.SetConfigOption("CPL_DEBUG", "ON")
    gdal.PushErrorHandler(_handler)

    dst_ds = gdal.Warp(
        "",
        src_ds,
        format="MEM",
        dstSRS=dst_srs,
        resampleAlg=resample_alg,
        width=src_ds.RasterXSize,
        height=src_ds.RasterYSize,
    )

    gdal.PopErrorHandler()
    gdal.SetConfigOption("GDAL_USE_MLX", None)
    gdal.SetConfigOption("CPL_DEBUG", None)
    del dst_ds

    mlx_msgs = [m for m in debug_msgs if "WARP_MLX" in m]
    return len(mlx_msgs) > 0


def bench_warp(src_ds, resample_alg, use_mlx, n_iter=7):
    """Benchmark a warp operation, return (median, stddev) in seconds."""
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)

    # Warm-up iteration (not timed) -- excludes MLX context init overhead
    gdal.SetConfigOption("GDAL_USE_MLX", "YES" if use_mlx else "NO")
    warmup_ds = gdal.Warp(
        "",
        src_ds,
        format="MEM",
        dstSRS=dst_srs,
        resampleAlg=resample_alg,
        width=src_ds.RasterXSize,
        height=src_ds.RasterYSize,
    )
    del warmup_ds
    gdal.SetConfigOption("GDAL_USE_MLX", None)

    times = []
    for _ in range(n_iter):
        gdal.SetConfigOption("GDAL_USE_MLX", "YES" if use_mlx else "NO")

        start = time.perf_counter()
        dst_ds = gdal.Warp(
            "",
            src_ds,
            format="MEM",
            dstSRS=dst_srs,
            resampleAlg=resample_alg,
            width=src_ds.RasterXSize,
            height=src_ds.RasterYSize,
        )
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        del dst_ds

        gdal.SetConfigOption("GDAL_USE_MLX", None)

    median = statistics.median(times)
    stdev = statistics.stdev(times) if len(times) > 1 else 0.0
    return median, stdev


def main():
    n_iter = 7

    writer = csv.writer(sys.stdout)
    writer.writerow([
        "size", "dtype", "bands", "resample",
        "cpu_median_sec", "cpu_stddev_sec",
        "gpu_median_sec", "gpu_stddev_sec",
        "speedup", "gpu_verified"
    ])

    configs = [
        # (xsize, ysize, dtype, dtype_name, nbands, resample_alg, alg_name)
        (1024, 1024, gdal.GDT_Byte, "Byte", 1, gdal.GRA_Bilinear, "Bilinear"),
        (1024, 1024, gdal.GDT_Byte, "Byte", 1, gdal.GRA_Cubic, "Cubic"),
        (1024, 1024, gdal.GDT_Byte, "Byte", 1, gdal.GRA_Lanczos, "Lanczos"),
        (2048, 2048, gdal.GDT_Byte, "Byte", 3, gdal.GRA_Bilinear, "Bilinear"),
        (2048, 2048, gdal.GDT_Byte, "Byte", 3, gdal.GRA_Cubic, "Cubic"),
        (2048, 2048, gdal.GDT_Byte, "Byte", 3, gdal.GRA_Lanczos, "Lanczos"),
        (4096, 4096, gdal.GDT_Byte, "Byte", 1, gdal.GRA_Cubic, "Cubic"),
        (4096, 4096, gdal.GDT_UInt16, "UInt16", 1, gdal.GRA_Cubic, "Cubic"),
        (4096, 4096, gdal.GDT_Float32, "Float32", 1, gdal.GRA_Cubic, "Cubic"),
        (4096, 4096, gdal.GDT_Float32, "Float32", 1, gdal.GRA_Lanczos, "Lanczos"),
        (8192, 8192, gdal.GDT_Byte, "Byte", 3, gdal.GRA_Cubic, "Cubic"),
        (8192, 8192, gdal.GDT_Float32, "Float32", 1, gdal.GRA_Lanczos, "Lanczos"),
        (10000, 10000, gdal.GDT_Byte, "Byte", 1, gdal.GRA_Cubic, "Cubic"),
        (10000, 10000, gdal.GDT_Float32, "Float32", 1, gdal.GRA_Lanczos, "Lanczos"),
    ]

    for xsize, ysize, dtype, dtype_name, nbands, resample_alg, alg_name in configs:
        size_str = f"{xsize}x{ysize}"
        print(f"# Benchmarking {size_str} {dtype_name} {nbands}band {alg_name}...",
              file=sys.stderr)

        src_ds = create_test_raster(xsize, ysize, dtype, nbands)

        # Verify GPU path is actually used before benchmarking
        gpu_verified = verify_gpu_path(src_ds, resample_alg)
        if not gpu_verified:
            print(f"#   WARNING: GPU path not verified for this config!",
                  file=sys.stderr)

        cpu_median, cpu_stdev = bench_warp(
            src_ds, resample_alg, use_mlx=False, n_iter=n_iter)
        gpu_median, gpu_stdev = bench_warp(
            src_ds, resample_alg, use_mlx=True, n_iter=n_iter)

        speedup = cpu_median / gpu_median if gpu_median > 0 else float("inf")

        writer.writerow([
            size_str, dtype_name, nbands, alg_name,
            f"{cpu_median:.4f}", f"{cpu_stdev:.4f}",
            f"{gpu_median:.4f}", f"{gpu_stdev:.4f}",
            f"{speedup:.2f}x",
            "YES" if gpu_verified else "NO"
        ])
        sys.stdout.flush()

        del src_ds

    print("# Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
