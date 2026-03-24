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

struct cudaDeviceProp
{
    char name[256];
    size_t totalGlobalMem;
    int major;
    int minor;
    // padding to match real struct size -- we only read the above fields
    char _pad[4096];
};

#define cudaSuccess 0

// Function pointer types
typedef cudaError_t (*pfnCudaGetDeviceCount)(int *);
typedef cudaError_t (*pfnCudaSetDevice)(int);
typedef cudaError_t (*pfnCudaGetDeviceProperties)(cudaDeviceProp *, int);
typedef cudaError_t (*pfnCudaDriverGetVersion)(int *);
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

// cudaMemcpyKind enum values
#define CUDA_MEMCPY_HOST_TO_DEVICE 1
#define CUDA_MEMCPY_DEVICE_TO_HOST 2

struct CUDADispatch
{
    void *hLib = nullptr;
    pfnCudaGetDeviceCount GetDeviceCount = nullptr;
    pfnCudaSetDevice SetDevice = nullptr;
    pfnCudaGetDeviceProperties GetDeviceProperties = nullptr;
    pfnCudaDriverGetVersion DriverGetVersion = nullptr;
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
    ok &=
        sLoadSym(g_cuda.hLib, g_cuda.GetDeviceProperties,
                 "cudaGetDeviceProperties");
    ok &=
        sLoadSym(g_cuda.hLib, g_cuda.DriverGetVersion, "cudaDriverGetVersion");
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

    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    if (g_cuda.GetDeviceProperties(&prop, nDeviceIndex) != cudaSuccess)
        return false;

    // Fill info struct
    memset(&g_info, 0, sizeof(g_info));
    g_info.nABIVersion = GDAL_CUDA_ABI_VERSION;
    g_cuda.DriverGetVersion(&g_info.nCUDADriverVersion);
    g_info.nDeviceCount = nCount;
    strncpy(g_info.szDeviceName, prop.name, sizeof(g_info.szDeviceName) - 1);
    g_info.nTotalMem = prop.totalGlobalMem;
    g_info.nComputeMajor = prop.major;
    g_info.nComputeMinor = prop.minor;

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
