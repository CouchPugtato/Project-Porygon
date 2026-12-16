#include "batch.h"
#include <math.h>
#include "timing.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
static HMODULE driver;
#define symbol(name) GetProcAddress(driver, name)
#else
#include <dlfcn.h>
static void *driver;
#define symbol(name) dlsym(driver, name)
#endif

_Static_assert(MEMORY == 128 && OUTPUTS == 257, "decoder kernel shape");

typedef unsigned long long Address;
static int (*init)(unsigned);
static int (*device)(int *, int);
static int (*retain)(void **, int);
static int (*current)(void *);
static int (*release)(int);
static int (*load)(void **, const char *);
static int (*function)(void **, void *, const char *);
static int (*allocate)(Address *, size_t);
static int (*upload)(Address, const void *, size_t);
static int (*download)(void *, Address, size_t);
static int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                     unsigned, void *, void **, void **);
static int (*free_device)(Address);
static int (*unload)(void *);
static void *context, *module, *kernel, *optimizer;
static Address weights_gpu, gradients, first, second;
static int gpu, mixed;
static Address x, dy, result;
static double elapsed;

#define BIND(fn, name) do { if (!(fn = (__typeof__(fn))symbol(name))) { \
    fprintf(stderr, "missing driver function %s\n", name); return 0; } } while (0)
#define CHECK(call) do { int status = (call); if (status) { \
    fprintf(stderr, "%s failed cuda status %d\n", #call, status); return 0; } } while (0)

int device_open(const char *path, int half) {
#ifdef _WIN32
    driver = LoadLibraryExA("nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    driver = dlopen("libcuda.so.1", RTLD_NOW);
#endif
    if (!driver || !getenv("CUDA_VISIBLE_DEVICES")) return 0;
    BIND(init, "cuInit");
    BIND(device, "cuDeviceGet");
    BIND(retain, "cuDevicePrimaryCtxRetain");
    BIND(current, "cuCtxSetCurrent");
    BIND(release, "cuDevicePrimaryCtxRelease_v2");
    BIND(load, "cuModuleLoad");
    BIND(function, "cuModuleGetFunction");
    BIND(allocate, "cuMemAlloc_v2");
    BIND(upload, "cuMemcpyHtoD_v2");
    BIND(download, "cuMemcpyDtoH_v2");
    BIND(launch, "cuLaunchKernel");
    BIND(free_device, "cuMemFree_v2");
    BIND(unload, "cuModuleUnload");
    CHECK(init(0));
    CHECK(device(&gpu, 0));
    CHECK(retain(&context, gpu));
    CHECK(current(context));
    CHECK(load(&module, path));
    CHECK(function(&kernel, module, "decoder"));
    CHECK(function(&optimizer, module, "adam"));
    CHECK(allocate(&x, LANES * MAX_STEPS * MEMORY * sizeof(float)));
    CHECK(allocate(&dy, LANES * MAX_STEPS * OUTPUTS * sizeof(float)));
    CHECK(allocate(&result, MEMORY * OUTPUTS * sizeof(float)));
    mixed = half;
    return 1;
}

int device_active(void) { return kernel != NULL; }
double device_seconds(void) { return elapsed; }

int device_project(Projection *records, int count, float *weights) {
    double start = wall_time();
    int rows = 0;
    for (int i = 0; i < count; i++) {
        Projection *r = records + i;
        if (r->rows < 1 || r->rows > MAX_STEPS) return 0;
        CHECK(upload(x + rows * sizeof(*r->x), r->x, r->rows * sizeof(*r->x)));
        CHECK(upload(dy + rows * sizeof(*r->dy), r->dy, r->rows * sizeof(*r->dy)));
        rows += r->rows;
    }
    void *args[] = {&x, &dy, &result, &rows, &mixed};
    CHECK(launch(kernel, (MEMORY * OUTPUTS + 127) / 128, 1, 1, 128, 1, 1, 0, NULL, args, NULL));
    CHECK(download(weights, result, MEMORY * OUTPUTS * sizeof(float)));
    elapsed += wall_time() - start;
    for (int i = 0; i < MEMORY * OUTPUTS; i++) if (!isfinite(weights[i])) return 0;
    return 1;
}

// moments stay on the device between snapshots
int device_adam(Trial *m, int count) {
    unsigned n = m->bytes / sizeof(float);
    float *g = (float *)m->grad;
    double sum = 0;
    for (unsigned i = 0; i < n; i++) sum += (double)g[i] * g[i];
    if (!isfinite(sum) || count <= 0) return 0;
    float scale = 1 / fmax(count, sqrt(sum));
    unsigned step = m->updates + 1;
    float s1 = 1 / (1 - pow(0.9, step)), s2 = 1 / (1 - pow(0.999, step));
    double start = wall_time();
    if (!weights_gpu) {
        CHECK(allocate(&weights_gpu, m->bytes));
        CHECK(allocate(&gradients, m->bytes));
        CHECK(allocate(&first, m->bytes));
        CHECK(allocate(&second, m->bytes));
        CHECK(upload(weights_gpu, m->w, m->bytes));
        CHECK(upload(first, m->first, m->bytes));
        CHECK(upload(second, m->second, m->bytes));
    }
    CHECK(upload(gradients, g, m->bytes));
    void *args[] = {&weights_gpu, &gradients, &first, &second, &n, &scale, &s1, &s2};
    CHECK(launch(optimizer, (n + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL));
    CHECK(download(m->w, weights_gpu, m->bytes));
    elapsed += wall_time() - start;
    for (unsigned i = 0; i < n; i++) if (!isfinite(((float *)m->w)[i])) return 0;
    memset(m->grad, 0, m->bytes);
    m->updates = step;
    return 1;
}

int device_sync(Trial *m) {
    if (!weights_gpu) return 1;
    CHECK(download(m->first, first, m->bytes));
    CHECK(download(m->second, second, m->bytes));
    for (size_t i = 0; i < m->bytes / sizeof(float); i++)
        if (!isfinite(((float *)m->first)[i]) || !isfinite(((float *)m->second)[i])) return 0;
    return 1;
}

void device_close(void) {
    if (!context) return;
    if (weights_gpu) {
        free_device(weights_gpu);
        free_device(gradients);
        free_device(first);
        free_device(second);
    }
    free_device(x);
    free_device(dy);
    free_device(result);
    unload(module);
    release(gpu);
}
