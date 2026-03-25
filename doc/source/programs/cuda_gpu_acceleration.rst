.. _cuda_gpu_acceleration:

================================================================================
CUDA GPU Acceleration
================================================================================

.. only:: html

    Optional GPU acceleration for selected GDAL algorithms using NVIDIA CUDA.

.. versionadded:: 3.11

Overview
--------

When built with CUDA support, GDAL can offload certain compute-intensive
operations to an NVIDIA GPU. The acceleration is implemented as a separate
plugin library (``libgdal_cuda``) that is loaded at runtime, so the core GDAL
library has no hard dependency on the CUDA toolkit.

Accelerated algorithms:

- **Warp resampling** — bilinear, cubic, and Lanczos (``gdalwarp``)
- **Grid IDW interpolation** — inverse distance weighting with power=2, no
  smoothing, no search radius (``gdal_grid``)
- **DEM processing** — hillshade, slope, and aspect (``gdaldem``)

All GPU code paths produce float32 results. When the output data type is not
Float32, an automatic conversion is performed after the GPU computation.

Building with CUDA
------------------

CUDA support requires the `NVIDIA CUDA Toolkit <https://developer.nvidia.com/cuda-toolkit>`__
(version 11.0 or later) and a compatible host compiler.

.. code-block:: bash

    cmake -DGDAL_BUILD_CUDA=ON \
          -DCMAKE_CUDA_ARCHITECTURES="75;80;86" \
          ..
    make -j$(nproc)

``CMAKE_CUDA_ARCHITECTURES`` should list the `compute capabilities
<https://developer.nvidia.com/cuda-gpus>`__ of the GPUs you intend to target.
Common values:

- ``75`` — Turing (RTX 20xx, T4)
- ``80`` — Ampere (A100)
- ``86`` — Ampere (RTX 30xx, A10)
- ``89`` — Ada Lovelace (RTX 40xx, L4)
- ``90`` — Hopper (H100)

Runtime Configuration
---------------------

GPU acceleration is **disabled by default**. Set the following configuration
options to control behaviour. They can be set via environment variables or
``CPLSetConfigOption()``.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``GDAL_USE_CUDA``
     - ``NO``
     - Master switch. Set to ``YES`` to enable GPU dispatch for supported
       algorithms.
   * - ``GDAL_CUDA_PLUGIN``
     - (auto)
     - Override the path to the ``libgdal_cuda`` shared library. By default
       GDAL searches standard library paths.
   * - ``GDAL_CUDA_MIN_PIXELS``
     - ``65536``
     - Minimum number of output pixels required before the GPU path is used.
       Smaller grids are faster on the CPU due to GPU launch overhead.
   * - ``GDAL_CUDA_DEVICE``
     - ``0``
     - Zero-based index of the CUDA device to use on multi-GPU systems.
   * - ``GDAL_CUDA_CHUNK_HEIGHT``
     - (auto)
     - For warp operations, the number of scanlines processed per GPU chunk.
       Smaller values give more frequent progress callbacks but increase
       overhead.

Example usage:

.. code-block:: bash

    # Enable GPU warp with Lanczos resampling
    export GDAL_USE_CUDA=YES
    gdalwarp -r lanczos input.tif output.tif

    # Enable GPU grid IDW interpolation
    export GDAL_USE_CUDA=YES
    gdal_grid -a invdist:power=2.0 -txe 0 100 -tye 0 100 -outsize 1024 1024 \
        points.csv output.tif

    # Enable GPU DEM hillshade
    export GDAL_USE_CUDA=YES
    gdaldem hillshade dem.tif hillshade.tif

Known Limitations
-----------------

- **Float32 precision only.** All GPU kernels operate in single-precision
  floating point. Results may differ slightly from the CPU path (typically
  within 1e-3 relative error for warp, 1e-2 for grid IDW).

- **No mask or nodata support in warp.** The GPU warp path does not handle
  validity masks or nodata values. If the input has nodata or masks, the CPU
  path is used automatically.

- **IDW constraints.** The GPU grid path only supports ``power=2.0`` with no
  smoothing and no search radius. Other IDW parameter combinations fall back
  to the CPU.

- **DEM algorithms.** Only hillshade, slope, and aspect are accelerated. Other
  ``gdaldem`` modes (color-relief, TRI, TPI, roughness) use the CPU path.

- **Data types.** The GPU warp kernel only supports Float32 input/output bands.
  The grid and DEM kernels accept any numeric input but always compute in
  Float32 internally.

- **Progress reporting.** For warp operations, progress is reported per GPU
  chunk rather than per scanline. For grid and DEM, progress jumps from 0% to
  100% after the single GPU kernel completes.

Fallback Behaviour
------------------

If a GPU operation fails for any reason (unsupported parameters, insufficient
device memory, kernel launch failure, etc.), GDAL silently falls back to the
equivalent CPU code path. A debug-level message is emitted via ``CPLDebug()``
with the tags ``WARP_CUDA``, ``GRID_CUDA``, or ``DEM_CUDA``.

To see these messages, set the ``CPL_DEBUG`` environment variable:

.. code-block:: bash

    export CPL_DEBUG=WARP_CUDA,GRID_CUDA,DEM_CUDA
