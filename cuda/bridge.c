#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUcontext;
typedef void* CUstream;

typedef CUresult (*cuInit_fn)(unsigned int);
typedef CUresult (*cuDeviceGet_fn)(CUdevice*, int);
typedef CUresult (*cuCtxCreate_fn)(CUcontext*, unsigned int, CUdevice);
typedef CUresult (*cuModuleLoadData_fn)(CUmodule*, const void*);
typedef CUresult (*cuModuleGetFunction_fn)(CUfunction*, CUmodule, const char*);
typedef CUresult (*cuMemAlloc_fn)(CUdeviceptr*, size_t);
typedef CUresult (*cuMemcpyHtoD_fn)(CUdeviceptr, const void*, size_t);
typedef CUresult (*cuMemcpyDtoH_fn)(void*, CUdeviceptr, size_t);
typedef CUresult (*cuLaunchKernel_fn)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    CUstream, void**, void**);
typedef CUresult (*cuCtxSynchronize_fn)(void);
typedef CUresult (*cuGetErrorString_fn)(CUresult, const char**);

typedef struct {
    void* library;
    int initialized;
    cuInit_fn cu_init;
    cuDeviceGet_fn cu_device_get;
    cuCtxCreate_fn cu_ctx_create;
    cuModuleLoadData_fn cu_module_load_data;
    cuModuleGetFunction_fn cu_module_get_function;
    cuMemAlloc_fn cu_mem_alloc;
    cuMemcpyHtoD_fn cu_memcpy_htod;
    cuMemcpyDtoH_fn cu_memcpy_dtoh;
    cuLaunchKernel_fn cu_launch_kernel;
    cuCtxSynchronize_fn cu_ctx_synchronize;
    cuGetErrorString_fn cu_get_error_string;
    CUcontext context;
    CUmodule module;
    CUfunction embed_kernel;
    CUfunction layernorm_kernel;
    CUfunction gemv_kernel;
    CUfunction lm_head_kernel;
    CUfunction attention_kernel;
    char last_error[512];
} CudaBridge;

static CudaBridge bridge;

static int fail(const char* operation, CUresult code) {
    const char* detail = NULL;
    if (bridge.cu_get_error_string != NULL && code > 0) {
        if (bridge.cu_get_error_string(code, &detail) != 0) {
            detail = NULL;
        }
    }
    if (detail != NULL) {
        snprintf(bridge.last_error, sizeof(bridge.last_error), "%s failed: %s (code %d)",
                 operation, detail, (int)code);
    } else {
        snprintf(bridge.last_error, sizeof(bridge.last_error), "%s failed (code %d)",
                 operation, (int)code);
    }
    return (int)code;
}

static int check(CUresult result, const char* operation) {
    if (result == 0) {
        return 0;
    }
    return fail(operation, result);
}

static int load_cuda_symbol(const char* name, void** out) {
    *out = dlsym(bridge.library, name);
    if (*out != NULL) {
        return 0;
    }
    snprintf(bridge.last_error, sizeof(bridge.last_error),
             "libcuda symbol not found: %s", name);
    return 1002;
}

#define LOAD_CUDA_SYMBOL(field, name) \
    do { \
        int status = load_cuda_symbol(name, (void**)&bridge.field); \
        if (status != 0) { return status; } \
    } while (0)

static int load_kernel(CUmodule module, const char* name, CUfunction* out) {
    CUresult result = bridge.cu_module_get_function(out, module, name);
    if (result != 0) {
        return check(result, name);
    }
    return 0;
}

static int read_file(const char* path, char** data, size_t* size) {
    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        snprintf(bridge.last_error, sizeof(bridge.last_error),
                 "cannot open CUDA kernel file: %s", path);
        return 1003;
    }
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    rewind(file);
    if (length <= 0) {
        fclose(file);
        snprintf(bridge.last_error, sizeof(bridge.last_error),
                 "CUDA kernel file is empty: %s", path);
        return 1003;
    }
    *data = (char*)malloc((size_t)length);
    if (*data == NULL || fread(*data, 1, (size_t)length, file) != (size_t)length) {
        free(*data);
        fclose(file);
        snprintf(bridge.last_error, sizeof(bridge.last_error),
                 "cannot read CUDA kernel file: %s", path);
        return 1003;
    }
    fclose(file);
    *size = (size_t)length;
    return 0;
}

int artery_cuda_initialize(const char* cubin_path, size_t cubin_path_length) {
    if (bridge.initialized) {
        return 0;
    }
    bridge.library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (bridge.library == NULL) {
        bridge.library = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (bridge.library == NULL) {
        snprintf(bridge.last_error, sizeof(bridge.last_error),
                 "libcuda.so.1 not found (is the NVIDIA driver available?)");
        return 1001;
    }

    LOAD_CUDA_SYMBOL(cu_init, "cuInit");
    LOAD_CUDA_SYMBOL(cu_device_get, "cuDeviceGet");
    LOAD_CUDA_SYMBOL(cu_ctx_create, "cuCtxCreate_v2");
    LOAD_CUDA_SYMBOL(cu_module_load_data, "cuModuleLoadData");
    LOAD_CUDA_SYMBOL(cu_module_get_function, "cuModuleGetFunction");
    LOAD_CUDA_SYMBOL(cu_mem_alloc, "cuMemAlloc_v2");
    LOAD_CUDA_SYMBOL(cu_memcpy_htod, "cuMemcpyHtoD_v2");
    LOAD_CUDA_SYMBOL(cu_memcpy_dtoh, "cuMemcpyDtoH_v2");
    LOAD_CUDA_SYMBOL(cu_launch_kernel, "cuLaunchKernel");
    LOAD_CUDA_SYMBOL(cu_ctx_synchronize, "cuCtxSynchronize");
    LOAD_CUDA_SYMBOL(cu_get_error_string, "cuGetErrorString");

    CUdevice device = 0;
    int status = check(bridge.cu_init(0), "cuInit");
    if (status != 0) return status;
    status = check(bridge.cu_device_get(&device, 0), "cuDeviceGet");
    if (status != 0) return status;
    status = check(bridge.cu_ctx_create(&bridge.context, 0, device), "cuCtxCreate");
    if (status != 0) return status;

    char* path = (char*)malloc(cubin_path_length + 1);
    if (path == NULL) {
        snprintf(bridge.last_error, sizeof(bridge.last_error), "out of memory");
        return 1003;
    }
    memcpy(path, cubin_path, cubin_path_length);
    path[cubin_path_length] = '\0';

    char* cubin = NULL;
    size_t cubin_size = 0;
    status = read_file(path, &cubin, &cubin_size);
    if (status != 0) {
        free(path);
        return status;
    }
    status = check(bridge.cu_module_load_data(&bridge.module, cubin), "cuModuleLoadData");
    free(cubin);
    if (status != 0) {
        snprintf(bridge.last_error, sizeof(bridge.last_error),
                 "cannot load CUDA kernels from %s", path);
        free(path);
        return status;
    }
    free(path);

    status = load_kernel(bridge.module, "embed_kernel", &bridge.embed_kernel);
    if (status != 0) return status;
    status = load_kernel(bridge.module, "layernorm_kernel", &bridge.layernorm_kernel);
    if (status != 0) return status;
    status = load_kernel(bridge.module, "gemv_kernel", &bridge.gemv_kernel);
    if (status != 0) return status;
    status = load_kernel(bridge.module, "lm_head_kernel", &bridge.lm_head_kernel);
    if (status != 0) return status;
    status = load_kernel(bridge.module, "attention_kernel", &bridge.attention_kernel);
    if (status != 0) return status;

    bridge.initialized = 1;
    bridge.last_error[0] = '\0';
    return 0;
}

const char* artery_cuda_last_error_text(void) {
    return bridge.last_error[0] == '\0' ? "unknown CUDA error" : bridge.last_error;
}

int artery_cuda_allocate(uint64_t byte_count, uint64_t* device_pointer) {
    if (!bridge.initialized) return 1004;
    CUdeviceptr pointer = 0;
    int status = check(bridge.cu_mem_alloc(&pointer, (size_t)byte_count), "cuMemAlloc");
    if (status == 0) {
        *device_pointer = (uint64_t)pointer;
    }
    return status;
}

int artery_cuda_upload(uint64_t device_pointer, const void* source_bytes, uint64_t byte_count) {
    if (!bridge.initialized) return 1004;
    return check(
        bridge.cu_memcpy_htod((CUdeviceptr)device_pointer, source_bytes, (size_t)byte_count),
        "cuMemcpyHtoD");
}

int artery_cuda_download(void* destination, uint64_t device_pointer, uint64_t byte_count) {
    if (!bridge.initialized) return 1004;
    int status = check(bridge.cu_ctx_synchronize(), "cuCtxSynchronize");
    if (status != 0) return status;
    return check(
        bridge.cu_memcpy_dtoh(destination, (CUdeviceptr)device_pointer, (size_t)byte_count),
        "cuMemcpyDtoH");
}

int artery_cuda_embed(
    uint64_t wte,
    uint64_t wpe,
    uint64_t hidden,
    int token,
    int pos,
    int d
) {
    if (!bridge.initialized) return 1004;
    void* args[] = { &wte, &wpe, &hidden, &token, &pos, &d };
    unsigned int blocks = (unsigned int)((d + 255) / 256);
    return check(
        bridge.cu_launch_kernel(
            bridge.embed_kernel, blocks, 1, 1, 256, 1, 1, 0, NULL, args, NULL),
        "embed_kernel");
}

int artery_cuda_layernorm(
    uint64_t src,
    uint64_t gamma,
    uint64_t beta,
    uint64_t dst,
    int n,
    float eps
) {
    if (!bridge.initialized) return 1004;
    void* args[] = { &src, &gamma, &beta, &dst, &n, &eps };
    return check(
        bridge.cu_launch_kernel(
            bridge.layernorm_kernel, 1, 1, 1, 256, 1, 1, 0, NULL, args, NULL),
        "layernorm_kernel");
}

int artery_cuda_gemv(
    uint64_t x,
    uint64_t weight,
    uint64_t bias,
    uint64_t y,
    int in_dim,
    int out_dim,
    int residual,
    int gelu
) {
    if (!bridge.initialized) return 1004;
    void* args[] = { &x, &weight, &bias, &y, &in_dim, &out_dim, &residual, &gelu };
    unsigned int blocks = (unsigned int)((out_dim + 31) / 32);
    return check(
        bridge.cu_launch_kernel(
            bridge.gemv_kernel, blocks, 1, 1, 32, 8, 1, 0, NULL, args, NULL),
        "gemv_kernel");
}

int artery_cuda_lm_head(
    uint64_t x,
    uint64_t wte,
    uint64_t logits,
    int d,
    int vocab
) {
    if (!bridge.initialized) return 1004;
    void* args[] = { &x, &wte, &logits, &d, &vocab };
    unsigned int blocks = (unsigned int)((vocab + 7) / 8);
    return check(
        bridge.cu_launch_kernel(
            bridge.lm_head_kernel, blocks, 1, 1, 256, 1, 1, 0, NULL, args, NULL),
        "lm_head_kernel");
}

int artery_cuda_attention(
    uint64_t qkv,
    uint64_t keys,
    uint64_t values,
    uint64_t out,
    int layer,
    int pos,
    int d,
    int max_pos,
    int heads,
    int head_dim,
    float scale
) {
    if (!bridge.initialized) return 1004;
    void* args[] = {
        &qkv, &keys, &values, &out, &layer, &pos,
        &d, &max_pos, &heads, &head_dim, &scale
    };
    unsigned int shared = (unsigned int)(pos + 1) * (unsigned int)sizeof(float);
    return check(
        bridge.cu_launch_kernel(
            bridge.attention_kernel,
            (unsigned int)heads, 1, 1, 32, 1, 1,
            shared, NULL, args, NULL),
        "attention_kernel");
}
