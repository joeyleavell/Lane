// The GPU side of the benchmark matrix: each kernel's SPIR-V from Lane
// (bench/lane/lane-out/bench-gpu/*.spv) and from GLSL (bench/out/glsl/*.spv)
// runs on the same buffers with the same push constants, alternating, and is
// timed with GPU timestamps around the dispatch alone. Both pipelines get
// Lane's requirements: a subgroup size of 32 and full subgroups.
//
//   harness <lane spv dir> <glsl spv dir> [more lane spv dirs]
// prints, like the CPU benches:
//   R <lane-gpu|glsl-gpu> <kernel> <checksum> <ms> <ms> ...
#include "../common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

enum { WARM = 5, REPS = 30, LANES = 32 };

static VkInstance instance;
static VkPhysicalDevice physical;
static VkDevice device;
static VkQueue queue;
static uint32_t family;
static VkCommandPool pool;
static VkCommandBuffer cmd;
static VkFence fence;
static VkQueryPool queries;
static double tick_ns;
static VkPhysicalDeviceMemoryProperties memory_props;
static uint32_t memory_type;

#define CHECK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #call, r_); exit(1); } } while (0)

static void init(void) {
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    CHECK(vkCreateInstance(&ici, NULL, &instance));
    uint32_t n = 1;
    vkEnumeratePhysicalDevices(instance, &n, &physical);
    if (!n) { fprintf(stderr, "no GPU\n"); exit(1); }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical, &props);
    tick_ns = props.limits.timestampPeriod;
    fprintf(stderr, "GPU: %s\n", props.deviceName);
    VkQueueFamilyProperties fams[16];
    uint32_t nf = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, fams);
    family = UINT32_MAX;
    for (uint32_t i = 0; i < nf && family == UINT32_MAX; i++) {
        if ((fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && fams[i].timestampValidBits) family = i;
    }
    if (family == UINT32_MAX) { fprintf(stderr, "no compute queue with timestamps\n"); exit(1); }
    VkPhysicalDeviceVulkan13Features f13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13,
        .bufferDeviceAddress = VK_TRUE, .scalarBlockLayout = VK_TRUE, .hostQueryReset = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12 };
    f2.features.shaderInt64 = VK_TRUE;
    // Maximal reconvergence where the GPU has it (Lane kernels that branch and vote ask for it).
    const char *exts[2];
    uint32_t next = 0;
    // HARNESS_STATS=1: the driver's statistics for each pipeline (instructions, registers).
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, .pipelineExecutableInfo = VK_TRUE };
    if (getenv("HARNESS_STATS")) {
        exts[next++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
        pe.pNext = f2.pNext;
        f2.pNext = &pe;
    }
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR mr = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR };
    VkPhysicalDeviceFeatures2 q = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &mr };
    vkGetPhysicalDeviceFeatures2(physical, &q);
    if (mr.shaderMaximalReconvergence) {
        exts[next++] = VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME;
        mr.pNext = f2.pNext;
        f2.pNext = &mr;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family, .queueCount = 1,
        .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = next, .ppEnabledExtensionNames = exts };
    CHECK(vkCreateDevice(physical, &dci, NULL, &device));
    vkGetDeviceQueue(device, family, 0, &queue);
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family };
    CHECK(vkCreateCommandPool(device, &cpci, NULL, &pool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    CHECK(vkAllocateCommandBuffers(device, &cai, &cmd));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(device, &fci, NULL, &fence));
    VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    CHECK(vkCreateQueryPool(device, &qpci, NULL, &queries));

    // Device-local memory the CPU can write and read (resizable BAR), so the
    // kernels read VRAM; else host memory, which would make GPU timings slow.
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
    VkMemoryPropertyFlags best = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    memory_type = UINT32_MAX;
    for (uint32_t i = 0; i < memory_props.memoryTypeCount && memory_type == UINT32_MAX; i++) {
        if ((memory_props.memoryTypes[i].propertyFlags & best) == best) memory_type = i;
    }
    if (memory_type == UINT32_MAX) { fprintf(stderr, "no device-local host-visible memory (resizable BAR off?)\n"); exit(1); }
}

typedef struct { VkBuffer buffer; VkDeviceMemory memory; void *map; uint64_t address, size; } Buf;

static Buf buf_new(uint64_t size) {
    Buf b = { .size = size };
    VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
    CHECK(vkCreateBuffer(device, &bci, NULL, &b.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, b.buffer, &req);
    VkMemoryAllocateFlagsInfo flags = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags, .allocationSize = req.size,
        .memoryTypeIndex = memory_type };
    CHECK(vkAllocateMemory(device, &mai, NULL, &b.memory));
    CHECK(vkBindBufferMemory(device, b.buffer, b.memory, 0));
    CHECK(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map));
    VkBufferDeviceAddressInfo bai = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b.buffer };
    b.address = vkGetBufferDeviceAddress(device, &bai);
    return b;
}

static void buf_free(Buf *b) {
    vkUnmapMemory(device, b->memory);
    vkDestroyBuffer(device, b->buffer, NULL);
    vkFreeMemory(device, b->memory, NULL);
}

typedef struct { VkShaderModule module; VkPipelineLayout layout; VkPipeline pipeline; } Pipe;

static Pipe pipe_new(const char *dir, const char *name, const char *entry, uint32_t push_size) {
    char path[1024];
    snprintf(path, sizeof path, "%s\\%s.spv", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t)size);
    fread(code, 1, (size_t)size, f);
    fclose(f);
    Pipe p;
    VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = (size_t)size, .pCode = code };
    CHECK(vkCreateShaderModule(device, &smci, NULL, &p.module));
    free(code);
    VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &range };
    CHECK(vkCreatePipelineLayout(device, &plci, NULL, &p.layout));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sub = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = LANES };
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = p.layout,
        .stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &sub,
                   .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = p.module, .pName = entry } };
    if (getenv("HARNESS_STATS")) cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, NULL, &p.pipeline));
    if (getenv("HARNESS_STATS")) {
        PFN_vkGetPipelineExecutableStatisticsKHR stats =
            (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR");
        VkPipelineExecutableInfoKHR ei = { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = p.pipeline, .executableIndex = 0 };
        VkPipelineExecutableStatisticKHR st[32];
        uint32_t n = 32;
        for (uint32_t i = 0; i < n; i++) st[i] = (VkPipelineExecutableStatisticKHR){ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR };
        if (stats && stats(device, &ei, &n, st) >= 0) {
            fprintf(stderr, "S %s %s", dir, name);
            for (uint32_t i = 0; i < n; i++) {
                if (st[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) fprintf(stderr, " | %s=%llu", st[i].name, (unsigned long long)st[i].value.u64);
                else if (st[i].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) fprintf(stderr, " | %s=%lld", st[i].name, (long long)st[i].value.i64);
            }
            fprintf(stderr, "\n");
        }
        // and the driver's code for it, in HARNESS_STATS's folder: <name>.<lane|glsl>.<representation>.txt
        PFN_vkGetPipelineExecutableInternalRepresentationsKHR reps =
            (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(device, "vkGetPipelineExecutableInternalRepresentationsKHR");
        VkPipelineExecutableInternalRepresentationKHR ir[8];
        uint32_t nr = 8;
        for (uint32_t i = 0; i < nr; i++) ir[i] = (VkPipelineExecutableInternalRepresentationKHR){ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR };
        if (reps && reps(device, &ei, &nr, ir) >= 0) {
            for (uint32_t i = 0; i < nr; i++) ir[i].pData = malloc(ir[i].dataSize + 1);
            if (reps(device, &ei, &nr, ir) >= 0) {
                for (uint32_t i = 0; i < nr; i++) {
                    char out[1400];
                    snprintf(out, sizeof out, "%s\\%s.%s.%u.txt", getenv("HARNESS_STATS"), name, strstr(dir, "glsl") ? "glsl" : "lane", i);
                    FILE *o = fopen(out, "wb");
                    if (o) { fwrite(ir[i].pData, 1, ir[i].dataSize, o); fclose(o); }
                    fprintf(stderr, "R %s: %s (%u bytes)\n", out, ir[i].name, (unsigned)ir[i].dataSize);
                }
            }
        }
    }
    return p;
}

static void pipe_free(Pipe *p) {
    vkDestroyPipeline(device, p->pipeline, NULL);
    vkDestroyPipelineLayout(device, p->layout, NULL);
    vkDestroyShaderModule(device, p->module, NULL);
}

// One dispatch, timed on the GPU: milliseconds.
static double run(Pipe *p, const void *push, uint32_t push_size, uint32_t groups) {
    vkResetQueryPool(device, queries, 0, 2);
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    CHECK(vkBeginCommandBuffer(cmd, &begin));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    vkCmdPushConstants(cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, 0);
    vkCmdDispatch(cmd, groups, 1, 1);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, 1);
    CHECK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    CHECK(vkQueueSubmit(queue, 1, &si, fence));
    CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
    CHECK(vkResetFences(device, 1, &fence));
    uint64_t t[2];
    CHECK(vkGetQueryPoolResults(device, queries, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return (double)(t[1] - t[0]) * tick_ns / 1.0e6;
}

// Push constants in Lane's layout: each value at its natural alignment.
typedef struct { uint8_t b[256]; uint32_t n; } Push;
static void push_raw(Push *p, const void *v, uint32_t size, uint32_t align) {
    p->n = (p->n + align - 1) & ~(align - 1);
    memcpy(p->b + p->n, v, size);
    p->n += size;
}
static void push_slice(Push *p, Buf *b, uint64_t count) { push_raw(p, &b->address, 8, 8); push_raw(p, &count, 8, 8); }
static void push_u32(Push *p, uint32_t v) { push_raw(p, &v, 4, 4); }
static void push_f32(Push *p, float v) { push_raw(p, &v, 4, 4); }

typedef double (*Checksum)(Buf *out);
static double check_f32(Buf *b) { double s = 0; const float *x = b->map; for (uint64_t i = 0; i < b->size / 4; i++) s += x[i]; return s; }
static double check_u32(Buf *b) { double s = 0; const uint32_t *x = b->map; for (uint64_t i = 0; i < b->size / 4; i++) s += x[i]; return s; }
static double check_rgb(Buf *b) {
    double s = 0;
    const float *x = b->map;
    for (uint64_t i = 0; i < b->size / 16; i++) s += (double)x[4 * i] + (double)x[4 * i + 1] + (double)x[4 * i + 2];
    return s;
}

// The folders compared: Lane's, GLSL's, then any others with Lane's SPIR-V (compilers or variants
// side by side: timed in turn in one run, so noise falls on all of them alike).
enum { MAX_DIRS = 8 };
static const char *dirs[MAX_DIRS];
static int dir_count;

// HARNESS_ONLY names one kernel to run (comparing builds): the others allocate and fill nothing.
static int wanted(const char *name) {
    const char *only = getenv("HARNESS_ONLY");
    return !only || !strcmp(only, name);
}

// Times `name` from Lane and from GLSL, alternating (and which goes first), then checks each one's output.
static void bench(const char *name, Push *push, uint32_t items, uint32_t group, Buf *out, Checksum check) {
    uint32_t size = (push->n + 3) & ~3u;
    Pipe pipes[MAX_DIRS];
    for (int k = 0; k < dir_count; k++) pipes[k] = pipe_new(dirs[k], name, k == 1 ? "main" : name, size);
    uint32_t groups = (items + group - 1) / group;
    static double ms[MAX_DIRS][REPS];
    for (int r = 0; r < WARM + REPS; r++) {
        for (int j = 0; j < dir_count; j++) {   // each first every other time: the second of a pair ran ~20% faster
            int k = r & 1 ? dir_count - 1 - j : j;
            double t = run(&pipes[k], push->b, size, groups);
            if (r >= WARM) ms[k][r - WARM] = t;
        }
    }
    for (int k = 0; k < dir_count; k++) {
        memset(out->map, 0, out->size);
        run(&pipes[k], push->b, size, groups);
        printf("R %s %s %.9g", k == 0 ? "lane-gpu" : k == 1 ? "glsl-gpu" : dirs[k], name, check(out));
        for (int r = 0; r < REPS; r++) printf(" %.4f", ms[k][r]);
        printf("\n");
        fflush(stdout);
        pipe_free(&pipes[k]);
    }
}

static void fill_unit(Buf *b, uint32_t stream) { float *x = b->map; for (uint32_t i = 0; i < b->size / 4; i++) x[i] = bench_unit(i, stream); }

int main(int argc, char **argv) {
    if (argc < 3 || argc - 1 > MAX_DIRS) { fprintf(stderr, "usage: harness <lane spv dir> <glsl spv dir> [more lane spv dirs]\n"); return 2; }
    dir_count = argc - 1;
    for (int i = 0; i < dir_count; i++) dirs[i] = argv[1 + i];
    init();
    const uint64_t N = BENCH_N;

    if (wanted("saxpy")) {   // saxpy
        Buf out = buf_new(N * 4), xs = buf_new(N * 4), ys = buf_new(N * 4);
        fill_unit(&xs, 1);
        fill_unit(&ys, 2);
        Push p = { 0 };
        push_slice(&p, &out, N); push_slice(&p, &xs, N); push_slice(&p, &ys, N); push_f32(&p, BENCH_SAXPY_A);
        bench("saxpy", &p, BENCH_N, 256, &out, check_f32);
        buf_free(&out); buf_free(&xs); buf_free(&ys);
    }
    if (wanted("sum_strided")) {   // sum
        Buf partials = buf_new((uint64_t)BENCH_PARTIALS * 4), xs = buf_new(N * 4);
        fill_unit(&xs, 1);
        Push p = { 0 };
        push_slice(&p, &partials, BENCH_PARTIALS); push_slice(&p, &xs, N);
        bench("sum_strided", &p, BENCH_PARTIALS, 256, &partials, check_f32);
        buf_free(&partials); buf_free(&xs);
    }
    if (wanted("mandelbrot")) {   // Mandelbrot
        uint64_t n = (uint64_t)BENCH_MW * BENCH_MW;
        Buf out = buf_new(n * 4);
        Push p = { 0 };
        push_slice(&p, &out, n); push_u32(&p, BENCH_MW); push_u32(&p, BENCH_MW);
        bench("mandelbrot", &p, (uint32_t)n, 64, &out, check_u32);
        buf_free(&out);
    }
    if (wanted("gather_table")) {   // gather
        Buf out = buf_new(N * 4), idx = buf_new(N * 4), table = buf_new((uint64_t)BENCH_TABLE * 4);
        uint32_t *ix = idx.map;
        for (uint32_t i = 0; i < BENCH_N; i++) ix[i] = bench_index(i, 5, BENCH_TABLE - 1);
        fill_unit(&table, 4);
        Push p = { 0 };
        push_slice(&p, &out, N); push_slice(&p, &idx, N); push_slice(&p, &table, BENCH_TABLE);
        bench("gather_table", &p, BENCH_N, 256, &out, check_f32);
        buf_free(&out); buf_free(&idx); buf_free(&table);
    }
    if (wanted("blur")) {   // blur
        uint64_t n = (uint64_t)BENCH_BW * BENCH_BW;
        Buf out = buf_new(n * 4), src = buf_new(n * 4);
        fill_unit(&src, 6);
        Push p = { 0 };
        push_slice(&p, &out, n); push_slice(&p, &src, n); push_u32(&p, BENCH_BW); push_u32(&p, BENCH_BW);
        bench("blur", &p, (uint32_t)n, 64, &out, check_f32);
        buf_free(&out); buf_free(&src);
    }
    if (wanted("shade")) {   // ray tracer
        uint64_t n = (uint64_t)BENCH_RW * BENCH_RH;
        Scene scene;
        Sphere sp[4];
        View view;
        bench_scene(&scene, sp, &view);
        Buf out = buf_new(n * 16), spheres = buf_new(sizeof sp);
        memcpy(spheres.map, sp, sizeof sp);
        Push p = { 0 };
        push_slice(&p, &out, n); push_slice(&p, &spheres, 4);
        push_raw(&p, &scene, sizeof scene, 4); push_raw(&p, &view, sizeof view, 4);
        bench("shade", &p, (uint32_t)n, 64, &out, check_rgb);
        buf_free(&out); buf_free(&spheres);
    }
    if (wanted("matmul")) {   // matmul
        uint64_t n = (uint64_t)BENCH_MN * BENCH_MN;
        Buf c = buf_new(n * 4), a = buf_new(n * 4), b = buf_new(n * 4);
        fill_unit(&a, 17);
        fill_unit(&b, 18);
        Push p = { 0 };
        push_slice(&p, &c, n); push_slice(&p, &a, n); push_slice(&p, &b, n);
        bench("matmul", &p, (uint32_t)n, BENCH_MN, &c, check_f32);
        buf_free(&c); buf_free(&a); buf_free(&b);
    }
    if (wanted("nbody")) {   // n-body
        uint64_t n = BENCH_NB;
        Buf out = buf_new(n * 4), x = buf_new(n * 4), y = buf_new(n * 4), z = buf_new(n * 4), m = buf_new(n * 4);
        fill_unit(&x, 13); fill_unit(&y, 14); fill_unit(&z, 15); fill_unit(&m, 16);
        Push p = { 0 };
        push_slice(&p, &out, n); push_slice(&p, &x, n); push_slice(&p, &y, n); push_slice(&p, &z, n); push_slice(&p, &m, n);
        bench("nbody", &p, (uint32_t)n, 64, &out, check_f32);
        buf_free(&out); buf_free(&x); buf_free(&y); buf_free(&z); buf_free(&m);
    }
    if (wanted("collatz")) {   // Collatz
        Buf steps = buf_new((uint64_t)BENCH_NC * 4);
        Push p = { 0 };
        push_slice(&p, &steps, BENCH_NC);
        bench("collatz", &p, BENCH_NC, 64, &steps, check_u32);
        buf_free(&steps);
    }
    if (wanted("grayscale")) {   // grayscale
        Buf out = buf_new(N * 4), px = buf_new(N * 4);
        uint32_t *c = px.map;
        for (uint32_t i = 0; i < BENCH_N; i++) c[i] = bench_index(i, 19, 0xFFFFFFFFu);
        Push p = { 0 };
        push_slice(&p, &out, N); push_slice(&p, &px, N);
        bench("grayscale", &p, BENCH_N, 256, &out, check_f32);
        buf_free(&out); buf_free(&px);
    }
    if (wanted("particles")) {   // particles
        uint64_t n = BENCH_NP;
        Buf out = buf_new(n * sizeof(Particle)), ps = buf_new(n * sizeof(Particle));
        Particle *q = ps.map;
        for (uint32_t i = 0; i < BENCH_NP; i++) q[i] = bench_particle(i);
        Push p = { 0 };
        push_slice(&p, &out, n); push_slice(&p, &ps, n); push_f32(&p, BENCH_DT);
        bench("particles", &p, (uint32_t)n, 64, &out, check_f32);
        buf_free(&out); buf_free(&ps);
    }
    if (wanted("horner")) {   // Horner
        Buf out = buf_new(N * 4), xs = buf_new(N * 4);
        fill_unit(&xs, 1);
        Push p = { 0 };
        push_slice(&p, &out, N); push_slice(&p, &xs, N);
        bench("horner", &p, BENCH_N, 256, &out, check_f32);
        buf_free(&out); buf_free(&xs);
    }
    return 0;
}
