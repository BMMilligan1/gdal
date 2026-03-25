/******************************************************************************
 *
 * Project:  GDAL CUDA GPU Acceleration Plugin
 * Purpose:  CUDA device management -- lazy context init, device query,
 *           GPU memory pool with pinned host memory.
 * Author:   GDAL contributors
 *
 ******************************************************************************
 * Copyright (c) 2026, GDAL contributors
 *
 * SPDX-License-Identifier: MIT
 ****************************************************************************/

#include "gdal_cuda_priv.h"

#include <cstdio>
#include <cstring>
#include <mutex>

/* -------------------------------------------------------------------- */
/*              Dynamic CUDA Runtime loading via dlopen                  */
/* -------------------------------------------------------------------- */

#ifdef _WIN32
#include <windows.h>
#define CUDA_LIB_NAME "cudart64_12.dll"
static void *sLoadLib(const char *name)
{
    return LoadLibraryA(name);
}
static void *sGetSym(void *lib, const char *sym)
{
    return (void *)GetProcAddress((HMODULE)lib, sym);
}
#else
#include <dlfcn.h>
#ifdef __APPLE__
#define CUDA_LIB_NAME "libcudart.dylib"
#else
#define CUDA_LIB_NAME "libcudart.so"
#endif
static void *sLoadLib(const char *name)
{
    return dlopen(name, RTLD_LAZY | RTLD_LOCAL);
}
static void *sGetSym(void *lib, const char *sym)
{
    return dlsym(lib, sym);
}
#endif

/* -------------------------------------------------------------------- */
/*                CUDA Runtime API function pointers                    */
/* -------------------------------------------------------------------- */

// Minimal subset of CUDA Runtime API we need
typedef int cudaError_t;
typedef void *cudaStream_t;

#define cudaSuccess 0

// cudaDeviceAttr enum values for cudaDeviceGetAttribute
#define cudaDevAttrComputeCapabilityMajor 75
#define cudaDevAttrComputeCapabilityMinor 76

// Function pointer types
typedef cudaError_t (*pfnCudaGetDeviceCount)(int *);
typedef cudaError_t (*pfnCudaSetDevice)(int);
typedef cudaError_t (*pfnCudaDeviceGetAttribute)(int *, int, int);
typedef cudaError_t (*pfnCudaDriverGetVersion)(int *);
typedef cudaError_t (*pfnCudaMemGetInfo)(size_t *, size_t *);
typedef cudaError_t (*pfnCudaMalloc)(void **, size_t);
typedef cudaError_t (*pfnCudaFree)(void *);
typedef cudaError_t (*pfnCudaMallocHost)(void **, size_t);
typedef cudaError_t (*pfnCudaFreeHost)(void *);
typedef cudaError_t (*pfnCudaMemcpy)(void *, const void *, size_t, int);
typedef cudaError_t (*pfnCudaMemcpyAsync)(void *, const void *, size_t, int,
                                          cudaStream_t);
typedef cudaError_t (*pfnCudaStreamCreate)(cudaStream_t *);
typedef cudaError_t (*pfnCudaStreamDestroy)(cudaStream_t);
typedef cudaError_t (*pfnCudaStreamSynchronize)(cudaStream_t);
typedef cudaError_t (*pfnCudaDeviceSynchronize)();

// cudaGetDeviceProperties uses an opaque buffer -- we only extract the
// device name (first 256 bytes) via a large buffer to avoid struct layout
// dependency on CUDA version.
typedef cudaError_t (*pfnCudaGetDeviceProperties)(void *, int);

// cudaMemcpyKind enum values
#define CUDA_MEMCPY_HOST_TO_DEVICE 1
#define CUDA_MEMCPY_DEVICE_TO_HOST 2

struct CUDADispatch
{
    void *hLib = nullptr;
    pfnCudaGetDeviceCount GetDeviceCount = nullptr;
    pfnCudaSetDevice SetDevice = nullptr;
    pfnCudaDeviceGetAttribute DeviceGetAttribute = nullptr;
    pfnCudaGetDeviceProperties GetDeviceProperties = nullptr;
    pfnCudaDriverGetVersion DriverGetVersion = nullptr;
    pfnCudaMemGetInfo MemGetInfo = nullptr;
    pfnCudaMalloc Malloc = nullptr;
    pfnCudaFree Free = nullptr;
    pfnCudaMallocHost MallocHost = nullptr;
    pfnCudaFreeHost FreeHost = nullptr;
    pfnCudaMemcpy Memcpy = nullptr;
    pfnCudaMemcpyAsync MemcpyAsync = nullptr;
    pfnCudaStreamCreate StreamCreate = nullptr;
    pfnCudaStreamDestroy StreamDestroy = nullptr;
    pfnCudaStreamSynchronize StreamSynchronize = nullptr;
    pfnCudaDeviceSynchronize DeviceSynchronize = nullptr;
};

/* -------------------------------------------------------------------- */
/*                    Singleton state                                   */
/* -------------------------------------------------------------------- */

static std::mutex g_mutex;
static bool g_bInitAttempted = false;
static bool g_bInitSucceeded = false;
static CUDADispatch g_cuda;
static GDALCUDAPluginInfo g_info;

/* -------------------------------------------------------------------- */
/*                       Helper: load symbol                            */
/* -------------------------------------------------------------------- */

template <typename T>
static bool sLoadSym(void *lib, T &fn, const char *name)
{
    fn = reinterpret_cast<T>(sGetSym(lib, name));
    return fn != nullptr;
}

/* -------------------------------------------------------------------- */
/*                  GDALCUDADeviceInit (internal)                       */
/* -------------------------------------------------------------------- */

bool GDALCUDADeviceInit(int nDeviceIndex)
{
    std::lock_guard<std::mutex> lock(g_mutex);

    if (g_bInitAttempted)
        return g_bInitSucceeded;
    g_bInitAttempted = true;

    // Allow device override via environment variable
    const char *pszDevice = getenv("GDAL_CUDA_DEVICE");
    if (pszDevice)
    {
        int nEnvDevice = atoi(pszDevice);
        if (nEnvDevice >= 0)
            nDeviceIndex = nEnvDevice;
    }

    // Try to load CUDA runtime
    g_cuda.hLib = sLoadLib(CUDA_LIB_NAME);
    if (!g_cuda.hLib)
    {
        // Try versioned names
        g_cuda.hLib = sLoadLib("libcudart.so.12");
        if (!g_cuda.hLib)
            g_cuda.hLib = sLoadLib("libcudart.so.11.0");
    }
    if (!g_cuda.hLib)
        return false;

    // Load all required symbols
    bool ok = true;
    ok &= sLoadSym(g_cuda.hLib, g_cuda.GetDeviceCount, "cudaGetDeviceCount");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.SetDevice, "cudaSetDevice");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.DeviceGetAttribute,
                   "cudaDeviceGetAttribute");
    ok &=
        sLoadSym(g_cuda.hLib, g_cuda.DriverGetVersion, "cudaDriverGetVersion");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.MemGetInfo, "cudaMemGetInfo");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.Malloc, "cudaMalloc");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.Free, "cudaFree");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.MallocHost, "cudaMallocHost");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.FreeHost, "cudaFreeHost");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.Memcpy, "cudaMemcpy");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.MemcpyAsync, "cudaMemcpyAsync");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.StreamCreate, "cudaStreamCreate");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.StreamDestroy, "cudaStreamDestroy");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.StreamSynchronize,
                   "cudaStreamSynchronize");
    ok &= sLoadSym(g_cuda.hLib, g_cuda.DeviceSynchronize,
                   "cudaDeviceSynchronize");
    // GetDeviceProperties is optional -- only used for device name
    sLoadSym(g_cuda.hLib, g_cuda.GetDeviceProperties,
             "cudaGetDeviceProperties");
    if (!ok)
        return false;

    // Query devices
    int nCount = 0;
    if (g_cuda.GetDeviceCount(&nCount) != cudaSuccess || nCount == 0)
        return false;

    if (nDeviceIndex < 0 || nDeviceIndex >= nCount)
        nDeviceIndex = 0;

    if (g_cuda.SetDevice(nDeviceIndex) != cudaSuccess)
        return false;

    // Fill info struct using stable attribute-based queries (no struct layout
    // dependency on CUDA version)
    memset(&g_info, 0, sizeof(g_info));
    g_info.nABIVersion = GDAL_CUDA_ABI_VERSION;
    if (g_cuda.DriverGetVersion(&g_info.nCUDADriverVersion) != cudaSuccess)
        g_info.nCUDADriverVersion = 0;
    g_info.nDeviceCount = nCount;

    // Query compute capability via cudaDeviceGetAttribute (stable ABI)
    int nMajor = 0, nMinor = 0;
    if (g_cuda.DeviceGetAttribute(&nMajor, cudaDevAttrComputeCapabilityMajor,
                                  nDeviceIndex) != cudaSuccess ||
        g_cuda.DeviceGetAttribute(&nMinor, cudaDevAttrComputeCapabilityMinor,
                                  nDeviceIndex) != cudaSuccess)
        return false;
    g_info.nComputeMajor = nMajor;
    g_info.nComputeMinor = nMinor;

    // Query total memory via cudaMemGetInfo (stable ABI)
    size_t nFreeMem = 0, nTotalMem = 0;
    if (g_cuda.MemGetInfo(&nFreeMem, &nTotalMem) != cudaSuccess)
        return false;
    g_info.nTotalMem = nTotalMem;

    // Extract device name from cudaGetDeviceProperties using an opaque buffer.
    // The name field is always at offset 0 (first 256 bytes) across CUDA versions.
    if (g_cuda.GetDeviceProperties)
    {
        char propBuf[8192];
        memset(propBuf, 0, sizeof(propBuf));
        if (g_cuda.GetDeviceProperties(propBuf, nDeviceIndex) == cudaSuccess)
        {
            strncpy(g_info.szDeviceName, propBuf,
                    sizeof(g_info.szDeviceName) - 1);
            g_info.szDeviceName[sizeof(g_info.szDeviceName) - 1] = '\0';
        }
    }

    g_bInitSucceeded = true;
    return true;
}

/* -------------------------------------------------------------------- */
/*                   Public query functions                             */
/* -------------------------------------------------------------------- */

bool GDALCUDAIsAvailable()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_bInitSucceeded;
}

const GDALCUDAPluginInfo *GDALCUDAGetInfo()
{
    return g_bInitSucceeded ? &g_info : nullptr;
}

/* -------------------------------------------------------------------- */
/*                     GPU Memory Helpers                               */
/* -------------------------------------------------------------------- */

void *GDALCUDAMalloc(size_t nBytes)
{
    void *p = nullptr;
    if (g_cuda.Malloc && g_cuda.Malloc(&p, nBytes) == cudaSuccess)
        return p;
    return nullptr;
}

void GDALCUDAFree(void *p)
{
    if (g_cuda.Free && p)
        g_cuda.Free(p);
}

void *GDALCUDAMallocHost(size_t nBytes)
{
    void *p = nullptr;
    if (g_cuda.MallocHost && g_cuda.MallocHost(&p, nBytes) == cudaSuccess)
        return p;
    return nullptr;
}

void GDALCUDAFreeHost(void *p)
{
    if (g_cuda.FreeHost && p)
        g_cuda.FreeHost(p);
}

int GDALCUDAMemcpyHtoD(void *dst, const void *src, size_t nBytes)
{
    if (!g_cuda.Memcpy)
        return -1;
    return g_cuda.Memcpy(dst, src, nBytes, CUDA_MEMCPY_HOST_TO_DEVICE);
}

int GDALCUDAMemcpyDtoH(void *dst, const void *src, size_t nBytes)
{
    if (!g_cuda.Memcpy)
        return -1;
    return g_cuda.Memcpy(dst, src, nBytes, CUDA_MEMCPY_DEVICE_TO_HOST);
}

int GDALCUDADeviceSynchronize()
{
    if (!g_cuda.DeviceSynchronize)
        return -1;
    return g_cuda.DeviceSynchronize();
}

/* -------------------------------------------------------------------- */
/*                     CUDA Stream Helpers                              */
/* -------------------------------------------------------------------- */

void *GDALCUDAStreamCreate()
{
    cudaStream_t stream = nullptr;
    if (g_cuda.StreamCreate && g_cuda.StreamCreate(&stream) == cudaSuccess)
        return stream;
    return nullptr;
}

void GDALCUDAStreamDestroy(void *stream)
{
    if (g_cuda.StreamDestroy && stream)
        g_cuda.StreamDestroy(static_cast<cudaStream_t>(stream));
}

int GDALCUDAStreamSynchronize(void *stream)
{
    if (!g_cuda.StreamSynchronize)
        return -1;
    return g_cuda.StreamSynchronize(static_cast<cudaStream_t>(stream));
}

int GDALCUDAMemcpyHtoDAsync(void *dst, const void *src, size_t nBytes,
                             void *stream)
{
    if (!g_cuda.MemcpyAsync)
        return -1;
    return g_cuda.MemcpyAsync(dst, src, nBytes, CUDA_MEMCPY_HOST_TO_DEVICE,
                              static_cast<cudaStream_t>(stream));
}

int GDALCUDAMemcpyDtoHAsync(void *dst, const void *src, size_t nBytes,
                             void *stream)
{
    if (!g_cuda.MemcpyAsync)
        return -1;
    return g_cuda.MemcpyAsync(dst, src, nBytes, CUDA_MEMCPY_DEVICE_TO_HOST,
                              static_cast<cudaStream_t>(stream));
}
