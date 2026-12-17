// gpu_stub.c: the GPU runtime, when lane.exe is built without the Vulkan
// headers (VULKAN_SDK unset): every entry point reports why.

struct LaneGpu { int unused; };
struct LaneGpuKernel { int unused; };

LaneGpu *lane_gpu_create(uint64_t heap_size, char *err, size_t err_size) {
    (void)heap_size;
    snprintf(err, err_size, "this lane.exe was built without the Vulkan headers; install the Vulkan SDK and rebuild");
    return NULL;
}
void lane_gpu_destroy(LaneGpu *gpu) { (void)gpu; }
const LaneGpuInfo *lane_gpu_info(LaneGpu *gpu) { (void)gpu; return NULL; }
void *lane_gpu_alloc(LaneGpu *gpu, uint64_t size, uint64_t align) { (void)gpu; (void)size; (void)align; return NULL; }
void lane_gpu_reset_heap(LaneGpu *gpu) { (void)gpu; }
bool lane_gpu_address(LaneGpu *gpu, const void *host, uint64_t *address) { (void)gpu; (void)host; (void)address; return false; }
LaneGpuKernel *lane_gpu_kernel(LaneGpu *gpu, const uint32_t *spirv, size_t words, const char *entry, uint32_t push_size,
                               uint32_t lanes, char *err, size_t err_size) {
    (void)gpu; (void)spirv; (void)words; (void)entry; (void)push_size; (void)lanes;
    snprintf(err, err_size, "no GPU runtime");
    return NULL;
}
bool lane_gpu_dispatch(LaneGpu *gpu, LaneGpuKernel *kernel, const void *push, uint32_t push_size, uint32_t gx,
                       uint32_t gy, uint32_t gz, char *err, size_t err_size) {
    (void)gpu; (void)kernel; (void)push; (void)push_size; (void)gx; (void)gy; (void)gz;
    snprintf(err, err_size, "no GPU runtime");
    return false;
}
bool lane_gpu_texture(LaneGpu *gpu, uint32_t index, uint32_t dims, uint32_t width, uint32_t height, uint32_t depth,
                      LaneTexelKind kind, uint32_t components, char *err, size_t err_size) {
    (void)gpu; (void)index; (void)dims; (void)width; (void)height; (void)depth; (void)kind; (void)components;
    snprintf(err, err_size, "no GPU runtime");
    return false;
}
bool lane_gpu_texture_write(LaneGpu *gpu, uint32_t index, const void *texels, uint64_t bytes, char *err, size_t err_size) {
    (void)gpu; (void)index; (void)texels; (void)bytes; snprintf(err, err_size, "no GPU runtime"); return false;
}
bool lane_gpu_texture_read(LaneGpu *gpu, uint32_t index, void *texels, uint64_t bytes, char *err, size_t err_size) {
    (void)gpu; (void)index; (void)texels; (void)bytes; snprintf(err, err_size, "no GPU runtime"); return false;
}
bool lane_gpu_sampler(LaneGpu *gpu, uint32_t index, uint32_t filter, uint32_t wrap, char *err, size_t err_size) {
    (void)gpu; (void)index; (void)filter; (void)wrap; snprintf(err, err_size, "no GPU runtime"); return false;
}
void lane_gpu_reset_textures(LaneGpu *gpu) { (void)gpu; }
