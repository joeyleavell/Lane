// lane_gpu.h: the Lane GPU runtime, a small Vulkan 1.3 compute layer.
//
// One device and one queue; one host-visible heap whose memory has device
// addresses (Lane slices and pointers are device addresses on the GPU);
// pipelines built from the compiler's SPIR-V with a required subgroup size
// (the lane count); and synchronous dispatches. Vulkan is loaded at run
// time from vulkan-1.dll, so programs do not link against the SDK.

#ifndef LANE_GPU_H
#define LANE_GPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct LaneGpu LaneGpu;
typedef struct LaneGpuKernel LaneGpuKernel;

typedef struct LaneGpuInfo {
    char     device_name[256];
    uint32_t min_lanes, max_lanes;      // subgroup sizes a pipeline may require
    uint32_t max_push_constants;
    bool     denorm_flush_f32;          // DenormFlushToZero for f32 is supported
    bool     maximal_reconvergence;     // VK_KHR_shader_maximal_reconvergence, enabled
    uint64_t heap_size;
} LaneGpuInfo;

// Creates the device. On failure returns NULL and writes the reason to `err`.
LaneGpu *lane_gpu_create(uint64_t heap_size, char *err, size_t err_size);
void lane_gpu_destroy(LaneGpu *gpu);
const LaneGpuInfo *lane_gpu_info(LaneGpu *gpu);

// Heap memory: a host pointer the CPU uses directly, with a device address.
void *lane_gpu_alloc(LaneGpu *gpu, uint64_t size, uint64_t align);
void lane_gpu_reset_heap(LaneGpu *gpu);
// The device address of host memory inside the heap; false outside it.
bool lane_gpu_address(LaneGpu *gpu, const void *host, uint64_t *address);

// Textures and samplers live in one bindless descriptor set (set 0):
// binding 0 sampled images, binding 1 storage images, binding 2 samplers.
// `index` is the texture's value in Lane code; the caller assigns them.
typedef enum LaneTexelKind { LANE_TEXEL_FLOAT, LANE_TEXEL_UINT, LANE_TEXEL_SINT } LaneTexelKind;
bool lane_gpu_texture(LaneGpu *gpu, uint32_t index, uint32_t dims, uint32_t width, uint32_t height, uint32_t depth,
                      LaneTexelKind kind, uint32_t components, char *err, size_t err_size);
bool lane_gpu_texture_write(LaneGpu *gpu, uint32_t index, const void *texels, uint64_t bytes, char *err, size_t err_size);
bool lane_gpu_texture_read(LaneGpu *gpu, uint32_t index, void *texels, uint64_t bytes, char *err, size_t err_size);
// filter: 0 nearest, 1 linear. wrap: 0 repeat, 1 clamp to edge, 2 mirrored repeat.
bool lane_gpu_sampler(LaneGpu *gpu, uint32_t index, uint32_t filter, uint32_t wrap, char *err, size_t err_size);
void lane_gpu_reset_textures(LaneGpu *gpu);

LaneGpuKernel *lane_gpu_kernel(LaneGpu *gpu, const uint32_t *spirv, size_t words, const char *entry,
                               uint32_t push_size, uint32_t lanes, char *err, size_t err_size);
// Runs a kernel and waits for it to finish.
bool lane_gpu_dispatch(LaneGpu *gpu, LaneGpuKernel *kernel, const void *push, uint32_t push_size,
                       uint32_t groups_x, uint32_t groups_y, uint32_t groups_z, char *err, size_t err_size);

#endif
