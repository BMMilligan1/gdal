.. _mlx_gpu_acceleration:

================================================================================
MLX (Apple Metal) GPU Acceleration
================================================================================

GDAL includes optional GPU acceleration using Apple's MLX framework
for three compute-intensive algorithms:

- **Warp resampling** (bilinear, cubic, Lanczos)
- **Grid IDW interpolation** (inverse distance weighted, power=2)
- **DEM processing** (hillshade, slope, aspect via Horn's method)

Requirements
------------

- Apple Silicon Mac (M1/M2/M3/M4 or later)
- macOS 13.0 or later
- MLX C++ library installed (``pip install mlx`` or build from source)
- GDAL built with ``-DGDAL_BUILD_MLX=ON``

Building
--------

``GDAL_BUILD_MLX=ON`` builds the MLX GPU plugin (``libgdal_mlx.dylib``) and
automatically enables the dispatch layer (``GDAL_USE_MLX_DISPATCH=ON``).

.. code-block:: bash

   # Full build: plugin + dispatch layer (requires MLX C++ library)
   cmake -DGDAL_BUILD_MLX=ON ..
   make -j

   # Dispatch layer only (no MLX library needed at compile time).
   # The plugin is loaded at runtime via dlopen.
   cmake -DGDAL_USE_MLX_DISPATCH=ON ..
   make -j

Configuration Options
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Option
     - Default
     - Description
   * - ``GDAL_USE_MLX``
     - NO
     - Runtime master switch to enable/disable MLX GPU acceleration
   * - ``GDAL_MLX_PLUGIN``
     - (auto)
     - Override path to libgdal_mlx.dylib plugin
   * - ``GDAL_MLX_MIN_PIXELS``
     - 65536
     - Minimum pixel count for GPU dispatch (below this, CPU is faster)
   * - ``GDAL_MLX_CHUNK_HEIGHT``
     - 512
     - Warp chunk height for progress reporting

Usage
-----

.. code-block:: bash

   # Enable MLX for gdalwarp
   GDAL_USE_MLX=YES gdalwarp -r cubic input.tif output.tif

   # Enable MLX for gdaldem
   GDAL_USE_MLX=YES gdaldem hillshade input.tif hillshade.tif

   # Enable with debug output
   CPL_DEBUG=ON GDAL_USE_MLX=YES gdalwarp -r lanczos input.tif output.tif

Supported Algorithms
--------------------

**Warp Resampling**

- Bilinear, Cubic, Lanczos interpolation
- Data types: Byte, UInt16, Int16, Float32
- No mask/validity support (falls back to CPU)

**Grid IDW Interpolation**

- Inverse Distance Weighted with power=2
- No smoothing, no search radius
- Output always computed as Float32

**DEM Processing**

- Hillshade (standard only, not combined/Igor/multidirectional)
- Slope (degrees or percent)
- Aspect (compass azimuth or trigonometric)
- Horn's gradient method only (not Zevenbergen-Thorne)
- No edge computation mode

Limitations
-----------

- macOS only (Apple Silicon required)
- Float32 precision on GPU (coordinates truncated from double)
- Large coordinate offsets may reduce sub-pixel accuracy
- Unsupported configurations silently fall back to CPU

Troubleshooting
---------------

To verify the GPU path is being used, enable debug output:

.. code-block:: bash

   CPL_DEBUG=ON GDAL_USE_MLX=YES gdaldem hillshade input.tif output.tif 2>&1 | grep MLX

Look for ``WARP_MLX``, ``GRID_MLX``, or ``DEM_MLX`` debug messages confirming
GPU dispatch. If no MLX messages appear, the operation fell back to CPU.
Common causes:

- Plugin not found (set ``GDAL_MLX_PLUGIN`` to the path of ``libgdal_mlx.dylib``)
- Image too small (below ``GDAL_MLX_MIN_PIXELS`` threshold)
- Unsupported algorithm variant (e.g., combined hillshade, Zevenbergen-Thorne)

Dispatch Priority
-----------------

CUDA and MLX are mutually exclusive in practice: CUDA targets Linux/Windows
with NVIDIA GPUs, while MLX targets macOS on Apple Silicon. If both were
somehow available, CUDA is tried first, then MLX, then CPU.
Each can be independently controlled via ``GDAL_USE_CUDA`` and ``GDAL_USE_MLX``.
