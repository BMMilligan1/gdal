# SPDX-License-Identifier: MIT
# Copyright (c) 2026, GDAL contributors
#
# Performance benchmark: CUDA GPU warp vs CPU warp.
#
# Usage:
#   python perftests/cuda_warp_bench.py
#
# Requires:
#   - GDAL built with GDAL_USE_CUDA_DISPATCH=ON
#   - libgdal_cuda.so plugin
#   - CUDA-capable GPU with working drivers
#
# Output: CSV-formatted timing results to stdout.

import csv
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


def bench_warp(src_ds, resample_alg, use_cuda, n_iter=3):
    """Benchmark a warp operation, return median time in seconds."""
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromEPSG(4326)

    times = []
    for _ in range(n_iter):
        gdal.SetConfigOption("GDAL_USE_CUDA", "YES" if use_cuda else "NO")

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

        gdal.SetConfigOption("GDAL_USE_CUDA", None)

    return sorted(times)[len(times) // 2]  # Median


def main():
    writer = csv.writer(sys.stdout)
    writer.writerow([
        "size", "dtype", "bands", "resample", "cpu_sec", "gpu_sec", "speedup"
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

        cpu_time = bench_warp(src_ds, resample_alg, use_cuda=False)
        gpu_time = bench_warp(src_ds, resample_alg, use_cuda=True)

        speedup = cpu_time / gpu_time if gpu_time > 0 else float("inf")

        writer.writerow([
            size_str, dtype_name, nbands, alg_name,
            f"{cpu_time:.4f}", f"{gpu_time:.4f}", f"{speedup:.2f}x"
        ])
        sys.stdout.flush()

        del src_ds

    print("# Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
