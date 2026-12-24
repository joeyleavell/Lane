// lane_gpu.c: the Lane GPU runtime (see lane_gpu.h).

#define VK_NO_PROTOTYPES
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lane_gpu.h"

#define LANE_VK_INSTANCE_FNS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceFormatProperties) \
    X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkEnumerateDeviceExtensionProperties)

#define LANE_VK_DEVICE_FNS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) \
    X(vkGetBufferDeviceAddress) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateCommandPool) \
    X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) \
    X(vkResetCommandBuffer) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier) \
    X(vkQueueSubmit) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences) X(vkDeviceWaitIdle) \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCreateImageView) \
    X(vkDestroyImageView) X(vkCreateSampler) X(vkDestroySampler) X(vkCreateDescriptorSetLayout) \
    X(vkDestroyDescriptorSetLayout) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) \
    X(vkUpdateDescriptorSets) X(vkCmdBindDescriptorSets) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) \
    X(vkCmdClearColorImage)

struct LaneGpuKernel {
    VkShaderModule   module;
    VkPipelineLayout layout;
    VkPipeline       pipeline;
    uint32_t         push_size;
    LaneGpuKernel   *next;
};

enum { LANE_MAX_TEXTURES = 4096, LANE_MAX_SAMPLERS = 256 };

typedef struct LaneGpuTexture {
    VkImage        image;
    VkImageView    view;
    VkDeviceMemory memory;
    uint32_t       width, height, depth;
} LaneGpuTexture;

struct LaneGpu {
    HMODULE                   dll;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
#define X(name) PFN_##name name;
    LANE_VK_INSTANCE_FNS(X)
    LANE_VK_DEVICE_FNS(X)
#undef X
    VkInstance       instance;
    VkPhysicalDevice physical;
    VkDevice         device;
    VkQueue          queue;
    uint32_t         queue_family;
    VkCommandPool    pool;
    VkCommandBuffer  cmd;
    VkFence          fence;
    VkDeviceMemory   heap_memory;
    VkBuffer         heap_buffer;
    uint8_t         *heap_host;
    uint64_t         heap_address, heap_size, heap_used;
    LaneGpuKernel   *kernels;
    LaneGpuInfo      info;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool      descriptor_pool;
    VkDescriptorSet       descriptors;
    LaneGpuTexture        textures[LANE_MAX_TEXTURES];
    VkSampler             samplers[LANE_MAX_SAMPLERS];
    VkBuffer              staging;
    VkDeviceMemory        staging_memory;
    uint8_t              *staging_host;
    uint64_t              staging_size;
    uint32_t              host_memory_type, device_memory_type;
};

static void gpu_err(char *err, size_t size, const char *fmt, const char *detail, int code) {
    if (err && size) snprintf(err, size, fmt, detail, code);
}

const LaneGpuInfo *lane_gpu_info(LaneGpu *gpu) { return &gpu->info; }

LaneGpu *lane_gpu_create(uint64_t heap_size, char *err, size_t err_size) {
    LaneGpu *g = calloc(1, sizeof *g);
    g->dll = LoadLibraryA("vulkan-1.dll");
    if (!g->dll) { gpu_err(err, err_size, "%s", "vulkan-1.dll not found: no Vulkan driver is installed", 0); free(g); return NULL; }
    g->vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void (*)(void))GetProcAddress(g->dll, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance create_instance = (PFN_vkCreateInstance)g->vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!create_instance) { gpu_err(err, err_size, "%s", "the Vulkan loader is unusable", 0); lane_gpu_destroy(g); return NULL; }

    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "lane",
                              .pEngineName = "lane", .apiVersion = VK_API_VERSION_1_3 };
    const char *layers[] = { "VK_LAYER_KHRONOS_validation" };
    const char *validate = getenv("LANE_GPU_VALIDATION");
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
                                 .enabledLayerCount = validate && *validate == '1' ? 1u : 0u, .ppEnabledLayerNames = layers };
    VkResult r = create_instance(&ici, NULL, &g->instance);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "vkCreateInstance failed (%s%d)", "", r); lane_gpu_destroy(g); return NULL; }
#define X(name) g->name = (PFN_##name)g->vkGetInstanceProcAddr(g->instance, #name);
    LANE_VK_INSTANCE_FNS(X)
#undef X

    // The first Vulkan 1.3 device with a compute queue, preferring a discrete GPU.
    VkPhysicalDevice devices[16];
    uint32_t n = 16;
    g->vkEnumeratePhysicalDevices(g->instance, &n, devices);
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        g->vkGetPhysicalDeviceProperties2(devices[i], &p);
        if (p.properties.apiVersion < VK_API_VERSION_1_3) continue;
        int score = p.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2
                  : p.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0;
        if (score > best_score) { best = (int)i; best_score = score; }
    }
    if (best < 0) { gpu_err(err, err_size, "%s", "no Vulkan 1.3 GPU found", 0); lane_gpu_destroy(g); return NULL; }
    g->physical = devices[best];

    VkPhysicalDeviceSubgroupSizeControlProperties sizes = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
    VkPhysicalDeviceFloatControlsProperties floats = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES, .pNext = &sizes };
    VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &floats };
    g->vkGetPhysicalDeviceProperties2(g->physical, &props);
    snprintf(g->info.device_name, sizeof g->info.device_name, "%s", props.properties.deviceName);
    g->info.min_lanes = sizes.minSubgroupSize;
    g->info.max_lanes = (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) ? sizes.maxSubgroupSize : sizes.minSubgroupSize;
    g->info.max_push_constants = props.properties.limits.maxPushConstantsSize;
    g->info.denorm_flush_f32 = floats.shaderDenormFlushToZeroFloat32;

    // Features the SPIR-V backend relies on.
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 feats = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    g->vkGetPhysicalDeviceFeatures2(g->physical, &feats);
    struct { VkBool32 have; const char *name; } need[] = {
        { feats.features.shaderInt64, "shaderInt64" }, { feats.features.shaderInt16, "shaderInt16" },
        { f12.shaderInt8, "shaderInt8" }, { f12.bufferDeviceAddress, "bufferDeviceAddress" },
        { f12.scalarBlockLayout, "scalarBlockLayout" }, { f12.storageBuffer8BitAccess, "storageBuffer8BitAccess" },
        { f12.storagePushConstant8, "storagePushConstant8" }, { f12.shaderSubgroupExtendedTypes, "shaderSubgroupExtendedTypes" },
        { f11.storageBuffer16BitAccess, "storageBuffer16BitAccess" }, { f11.storagePushConstant16, "storagePushConstant16" },
        { f13.subgroupSizeControl, "subgroupSizeControl" }, { f13.computeFullSubgroups, "computeFullSubgroups" },
        { f12.runtimeDescriptorArray, "runtimeDescriptorArray" }, { f12.descriptorBindingPartiallyBound, "descriptorBindingPartiallyBound" },
    };
    for (size_t i = 0; i < sizeof need / sizeof need[0]; i++) {
        if (!need[i].have) {
            gpu_err(err, err_size, "the GPU lacks the %s feature", need[i].name, 0);
            lane_gpu_destroy(g);
            return NULL;
        }
    }
    VkPhysicalDeviceVulkan13Features e13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceVulkan12Features e12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &e13,
        .shaderInt8 = VK_TRUE, .bufferDeviceAddress = VK_TRUE, .scalarBlockLayout = VK_TRUE, .storageBuffer8BitAccess = VK_TRUE,
        .storagePushConstant8 = VK_TRUE, .shaderSubgroupExtendedTypes = VK_TRUE, .shaderFloat16 = f12.shaderFloat16,
        .runtimeDescriptorArray = VK_TRUE, .descriptorBindingPartiallyBound = VK_TRUE,
        .shaderBufferInt64Atomics = f12.shaderBufferInt64Atomics, .shaderSharedInt64Atomics = f12.shaderSharedInt64Atomics,
        .shaderSampledImageArrayNonUniformIndexing = f12.shaderSampledImageArrayNonUniformIndexing,
        .shaderStorageImageArrayNonUniformIndexing = f12.shaderStorageImageArrayNonUniformIndexing };
    VkPhysicalDeviceVulkan11Features e11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &e12,
        .storageBuffer16BitAccess = VK_TRUE, .storagePushConstant16 = VK_TRUE };
    VkPhysicalDeviceFeatures2 enable = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &e11 };
    // Maximal reconvergence, where the GPU has it: kernels that branch on varying conditions and
    // vote ask for it (the invocations running together are then exactly the lanes that are on).
    const char *exts[1];
    uint32_t next = 0;
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR mr = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR };
    {
        VkExtensionProperties ext[512];
        uint32_t ne = 512;
        if (g->vkEnumerateDeviceExtensionProperties(g->physical, NULL, &ne, ext) >= 0) {
            for (uint32_t i = 0; i < ne; i++) {
                if (strcmp(ext[i].extensionName, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)) continue;
                VkPhysicalDeviceFeatures2 q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &mr };
                g->vkGetPhysicalDeviceFeatures2(g->physical, &q);
                if (mr.shaderMaximalReconvergence) {
                    exts[next++] = VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME;
                    mr.pNext = enable.pNext;
                    enable.pNext = &mr;
                    g->info.maximal_reconvergence = true;
                }
            }
        }
    }
    enable.features.shaderInt64 = VK_TRUE;
    enable.features.shaderInt16 = VK_TRUE;
    enable.features.shaderFloat64 = feats.features.shaderFloat64;
    enable.features.shaderStorageImageExtendedFormats = feats.features.shaderStorageImageExtendedFormats;
    enable.features.shaderStorageImageWriteWithoutFormat = feats.features.shaderStorageImageWriteWithoutFormat;
    enable.features.shaderStorageImageReadWithoutFormat = feats.features.shaderStorageImageReadWithoutFormat;

    VkQueueFamilyProperties families[16];
    uint32_t nf = 16;
    g->vkGetPhysicalDeviceQueueFamilyProperties(g->physical, &nf, families);
    g->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < nf; i++) {
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { g->queue_family = i; break; }
    }
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g->queue_family,
                                    .queueCount = 1, .pQueuePriorities = &priority };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &enable, .queueCreateInfoCount = 1,
                               .pQueueCreateInfos = &qci, .enabledExtensionCount = next, .ppEnabledExtensionNames = exts };
    r = g->vkCreateDevice(g->physical, &dci, NULL, &g->device);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "vkCreateDevice failed (%s%d)", "", r); lane_gpu_destroy(g); return NULL; }
#define X(name) g->name = (PFN_##name)g->vkGetDeviceProcAddr(g->device, #name);
    LANE_VK_DEVICE_FNS(X)
#undef X
    g->vkGetDeviceQueue(g->device, g->queue_family, 0, &g->queue);

    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g->queue_family };
    g->vkCreateCommandPool(g->device, &pci, NULL, &g->pool);
    VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g->pool,
                                        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    g->vkAllocateCommandBuffers(g->device, &cai, &g->cmd);
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    g->vkCreateFence(g->device, &fci, NULL, &g->fence);

    // The heap: one buffer in host-visible, coherent memory (device-local too
    // when the GPU offers it), with a device address.
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = heap_size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    r = g->vkCreateBuffer(g->device, &bci, NULL, &g->heap_buffer);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "vkCreateBuffer failed (%s%d)", "", r); lane_gpu_destroy(g); return NULL; }
    VkMemoryRequirements req;
    g->vkGetBufferMemoryRequirements(g->device, g->heap_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    g->vkGetPhysicalDeviceMemoryProperties(g->physical, &mem);
    VkMemoryPropertyFlags want[] = {
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    };
    uint32_t type = UINT32_MAX;
    for (int w = 0; w < 2 && type == UINT32_MAX; w++) {
        for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
            bool fits = (req.memoryTypeBits >> i) & 1;
            bool props_ok = (mem.memoryTypes[i].propertyFlags & want[w]) == want[w];
            bool big = mem.memoryHeaps[mem.memoryTypes[i].heapIndex].size >= heap_size;
            if (fits && props_ok && big) { type = i; break; }
        }
    }
    if (type == UINT32_MAX) { gpu_err(err, err_size, "%s", "no host-visible memory for the heap", 0); lane_gpu_destroy(g); return NULL; }
    VkMemoryAllocateFlagsInfo flags = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
                                 .allocationSize = req.size, .memoryTypeIndex = type };
    r = g->vkAllocateMemory(g->device, &mai, NULL, &g->heap_memory);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "allocating the heap failed (%s%d)", "", r); lane_gpu_destroy(g); return NULL; }
    g->vkBindBufferMemory(g->device, g->heap_buffer, g->heap_memory, 0);
    g->vkMapMemory(g->device, g->heap_memory, 0, VK_WHOLE_SIZE, 0, (void **)&g->heap_host);
    VkBufferDeviceAddressInfo bai = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = g->heap_buffer };
    g->heap_address = g->vkGetBufferDeviceAddress(g->device, &bai);
    g->heap_size = heap_size;
    g->info.heap_size = heap_size;
    g->host_memory_type = type;
    g->device_memory_type = UINT32_MAX;
    for (uint32_t i = 0; i < mem.memoryTypeCount && g->device_memory_type == UINT32_MAX; i++) {
        if (mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) g->device_memory_type = i;
    }

    // The bindless descriptor set every kernel sees.
    VkDescriptorSetLayoutBinding bindings[3] = {
        { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, LANE_MAX_TEXTURES, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, LANE_MAX_TEXTURES, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        { 2, VK_DESCRIPTOR_TYPE_SAMPLER, LANE_MAX_SAMPLERS, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
    };
    VkDescriptorBindingFlags bflags[3] = { VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
                                           VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT };
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
                                                        .bindingCount = 3, .pBindingFlags = bflags };
    VkDescriptorSetLayoutCreateInfo dsl = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bfi,
                                            .bindingCount = 3, .pBindings = bindings };
    g->vkCreateDescriptorSetLayout(g->device, &dsl, NULL, &g->set_layout);
    VkDescriptorPoolSize sizes_[3] = { { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, LANE_MAX_TEXTURES },
                                       { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, LANE_MAX_TEXTURES },
                                       { VK_DESCRIPTOR_TYPE_SAMPLER, LANE_MAX_SAMPLERS } };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1,
                                       .poolSizeCount = 3, .pPoolSizes = sizes_ };
    g->vkCreateDescriptorPool(g->device, &dpi, NULL, &g->descriptor_pool);
    VkDescriptorSetAllocateInfo dsa = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g->descriptor_pool,
                                        .descriptorSetCount = 1, .pSetLayouts = &g->set_layout };
    r = g->vkAllocateDescriptorSets(g->device, &dsa, &g->descriptors);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "allocating the descriptor set failed (%s%d)", "", r); lane_gpu_destroy(g); return NULL; }
    return g;
}

// ---------------------------------------------------------------------------
// One-time commands, with a full memory barrier first: simple, and correct
// against everything submitted before.

static void gpu_begin(LaneGpu *g) {
    g->vkResetCommandBuffer(g->cmd, 0);
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    g->vkBeginCommandBuffer(g->cmd, &bi);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
    g->vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static bool gpu_submit(LaneGpu *g, char *err, size_t err_size) {
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                           .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT };
    g->vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    g->vkEndCommandBuffer(g->cmd);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g->cmd };
    g->vkResetFences(g->device, 1, &g->fence);
    VkResult r = g->vkQueueSubmit(g->queue, 1, &si, g->fence);
    if (r == VK_SUCCESS) r = g->vkWaitForFences(g->device, 1, &g->fence, VK_TRUE, 10ull * 1000 * 1000 * 1000);
    if (r != VK_SUCCESS) {
        gpu_err(err, err_size, "the GPU work failed (%s%d)", r == VK_TIMEOUT ? "timed out after 10 s, " : "", r);
        return false;
    }
    return true;
}

static uint32_t memory_type(LaneGpu *g, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mem;
    g->vkGetPhysicalDeviceMemoryProperties(g->physical, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
        if (((bits >> i) & 1) && (mem.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

static bool staging_reserve(LaneGpu *g, uint64_t bytes, char *err, size_t err_size) {
    if (bytes <= g->staging_size) return true;
    if (g->staging) {
        g->vkDestroyBuffer(g->device, g->staging, NULL);
        g->vkFreeMemory(g->device, g->staging_memory, NULL);
    }
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
                               .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT };
    g->vkCreateBuffer(g->device, &bci, NULL, &g->staging);
    VkMemoryRequirements req;
    g->vkGetBufferMemoryRequirements(g->device, g->staging, &req);
    uint32_t type = memory_type(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type };
    if (type == UINT32_MAX || g->vkAllocateMemory(g->device, &mai, NULL, &g->staging_memory) != VK_SUCCESS) {
        gpu_err(err, err_size, "%s", "cannot allocate a staging buffer", 0);
        g->vkDestroyBuffer(g->device, g->staging, NULL);
        g->staging = VK_NULL_HANDLE;
        g->staging_size = 0;
        return false;
    }
    g->vkBindBufferMemory(g->device, g->staging, g->staging_memory, 0);
    g->vkMapMemory(g->device, g->staging_memory, 0, VK_WHOLE_SIZE, 0, (void **)&g->staging_host);
    g->staging_size = bytes;
    return true;
}

static void destroy_texture(LaneGpu *g, LaneGpuTexture *t) {
    if (t->view) g->vkDestroyImageView(g->device, t->view, NULL);
    if (t->image) g->vkDestroyImage(g->device, t->image, NULL);
    if (t->memory) g->vkFreeMemory(g->device, t->memory, NULL);
    memset(t, 0, sizeof *t);
}

void lane_gpu_reset_textures(LaneGpu *g) {
    g->vkDeviceWaitIdle(g->device);
    for (uint32_t i = 0; i < LANE_MAX_TEXTURES; i++) if (g->textures[i].image) destroy_texture(g, &g->textures[i]);
    for (uint32_t i = 0; i < LANE_MAX_SAMPLERS; i++) {
        if (g->samplers[i]) { g->vkDestroySampler(g->device, g->samplers[i], NULL); g->samplers[i] = VK_NULL_HANDLE; }
    }
}

bool lane_gpu_texture(LaneGpu *g, uint32_t index, uint32_t dims, uint32_t width, uint32_t height, uint32_t depth,
                      LaneTexelKind kind, uint32_t components, char *err, size_t err_size) {
    if (index >= LANE_MAX_TEXTURES) { gpu_err(err, err_size, "%s", "too many textures", 0); return false; }
    static const VkFormat formats[3][5] = {
        { 0, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, 0, VK_FORMAT_R32G32B32A32_SFLOAT },
        { 0, VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, 0, VK_FORMAT_R32G32B32A32_UINT },
        { 0, VK_FORMAT_R32_SINT, VK_FORMAT_R32G32_SINT, 0, VK_FORMAT_R32G32B32A32_SINT },
    };
    VkFormat format = components <= 4 ? formats[kind][components] : VK_FORMAT_UNDEFINED;
    if (!format) { gpu_err(err, err_size, "%s", "unsupported texel format", 0); return false; }
    VkFormatProperties fp;
    g->vkGetPhysicalDeviceFormatProperties(g->physical, format, &fp);
    VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                                VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((fp.optimalTilingFeatures & need) != need) {
        gpu_err(err, err_size, "this GPU cannot sample and store this texel format (%s%d)", "", (int)format);
        return false;
    }
    LaneGpuTexture *t = &g->textures[index];
    if (t->image) destroy_texture(g, t);
    VkImageCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = dims == 1 ? VK_IMAGE_TYPE_1D : dims == 2 ? VK_IMAGE_TYPE_2D : VK_IMAGE_TYPE_3D, .format = format,
        .extent = { width, dims > 1 ? height : 1, dims > 2 ? depth : 1 }, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED };
    VkResult r = g->vkCreateImage(g->device, &ici, NULL, &t->image);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "vkCreateImage failed (%s%d)", "", r); return false; }
    VkMemoryRequirements req;
    g->vkGetImageMemoryRequirements(g->device, t->image, &req);
    uint32_t type = memory_type(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type };
    if (type == UINT32_MAX || g->vkAllocateMemory(g->device, &mai, NULL, &t->memory) != VK_SUCCESS) {
        gpu_err(err, err_size, "%s", "cannot allocate texture memory", 0);
        destroy_texture(g, t);
        return false;
    }
    g->vkBindImageMemory(g->device, t->image, t->memory, 0);
    VkImageViewCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->image,
        .viewType = dims == 1 ? VK_IMAGE_VIEW_TYPE_1D : dims == 2 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_3D,
        .format = format, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
    g->vkCreateImageView(g->device, &vci, NULL, &t->view);
    t->width = width;
    t->height = dims > 1 ? height : 1;
    t->depth = dims > 2 ? depth : 1;

    // To GENERAL (used for sampling, storage and transfers alike), zeroed.
    gpu_begin(g);
    VkImageMemoryBarrier ib = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = t->image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
    g->vkCmdPipelineBarrier(g->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &ib);
    VkClearColorValue zero = {0};
    VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    g->vkCmdClearColorImage(g->cmd, t->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    if (!gpu_submit(g, err, err_size)) return false;

    VkDescriptorImageInfo info = { .imageView = t->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
    VkWriteDescriptorSet writes[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->descriptors, .dstBinding = 0, .dstArrayElement = index,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &info },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->descriptors, .dstBinding = 1, .dstArrayElement = index,
          .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &info },
    };
    g->vkUpdateDescriptorSets(g->device, 2, writes, 0, NULL);
    return true;
}

static bool texture_copy(LaneGpu *g, uint32_t index, void *texels, uint64_t bytes, bool to_gpu, char *err, size_t err_size) {
    if (index >= LANE_MAX_TEXTURES || !g->textures[index].image) { gpu_err(err, err_size, "%s", "no such texture", 0); return false; }
    LaneGpuTexture *t = &g->textures[index];
    if (!staging_reserve(g, bytes, err, err_size)) return false;
    if (to_gpu) memcpy(g->staging_host, texels, bytes);
    gpu_begin(g);
    VkBufferImageCopy region = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { t->width, t->height, t->depth } };
    if (to_gpu) g->vkCmdCopyBufferToImage(g->cmd, g->staging, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    else g->vkCmdCopyImageToBuffer(g->cmd, t->image, VK_IMAGE_LAYOUT_GENERAL, g->staging, 1, &region);
    if (!gpu_submit(g, err, err_size)) return false;
    if (!to_gpu) memcpy(texels, g->staging_host, bytes);
    return true;
}

bool lane_gpu_texture_write(LaneGpu *g, uint32_t index, const void *texels, uint64_t bytes, char *err, size_t err_size) {
    return texture_copy(g, index, (void *)texels, bytes, true, err, err_size);
}

bool lane_gpu_texture_read(LaneGpu *g, uint32_t index, void *texels, uint64_t bytes, char *err, size_t err_size) {
    return texture_copy(g, index, texels, bytes, false, err, err_size);
}

bool lane_gpu_sampler(LaneGpu *g, uint32_t index, uint32_t filter, uint32_t wrap, char *err, size_t err_size) {
    if (index >= LANE_MAX_SAMPLERS) { gpu_err(err, err_size, "%s", "too many samplers", 0); return false; }
    VkSamplerAddressMode mode = wrap == 0 ? VK_SAMPLER_ADDRESS_MODE_REPEAT : wrap == 1 ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
                              : VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    VkFilter f = filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = f, .minFilter = f,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = mode, .addressModeV = mode, .addressModeW = mode,
        .maxLod = 0.0f };
    if (g->samplers[index]) g->vkDestroySampler(g->device, g->samplers[index], NULL);
    if (g->vkCreateSampler(g->device, &sci, NULL, &g->samplers[index]) != VK_SUCCESS) {
        gpu_err(err, err_size, "%s", "vkCreateSampler failed", 0);
        return false;
    }
    VkDescriptorImageInfo info = { .sampler = g->samplers[index] };
    VkWriteDescriptorSet w = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g->descriptors, .dstBinding = 2,
                               .dstArrayElement = index, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
                               .pImageInfo = &info };
    g->vkUpdateDescriptorSets(g->device, 1, &w, 0, NULL);
    return true;
}

void lane_gpu_destroy(LaneGpu *g) {
    if (!g) return;
    if (g->device) {
        g->vkDeviceWaitIdle(g->device);
        for (LaneGpuKernel *k = g->kernels; k;) {
            LaneGpuKernel *next = k->next;
            g->vkDestroyPipeline(g->device, k->pipeline, NULL);
            g->vkDestroyPipelineLayout(g->device, k->layout, NULL);
            g->vkDestroyShaderModule(g->device, k->module, NULL);
            free(k);
            k = next;
        }
        lane_gpu_reset_textures(g);
        if (g->staging) { g->vkDestroyBuffer(g->device, g->staging, NULL); g->vkFreeMemory(g->device, g->staging_memory, NULL); }
        if (g->descriptor_pool) g->vkDestroyDescriptorPool(g->device, g->descriptor_pool, NULL);
        if (g->set_layout) g->vkDestroyDescriptorSetLayout(g->device, g->set_layout, NULL);
        if (g->heap_buffer) g->vkDestroyBuffer(g->device, g->heap_buffer, NULL);
        if (g->heap_memory) g->vkFreeMemory(g->device, g->heap_memory, NULL);
        if (g->fence) g->vkDestroyFence(g->device, g->fence, NULL);
        if (g->pool) g->vkDestroyCommandPool(g->device, g->pool, NULL);
        g->vkDestroyDevice(g->device, NULL);
    }
    if (g->instance) g->vkDestroyInstance(g->instance, NULL);
    if (g->dll) FreeLibrary(g->dll);
    free(g);
}

void *lane_gpu_alloc(LaneGpu *g, uint64_t size, uint64_t align) {
    if (!align) align = 1;
    uint64_t start = (g->heap_used + align - 1) & ~(align - 1);
    if (start + size > g->heap_size) return NULL;
    g->heap_used = start + size;
    memset(g->heap_host + start, 0, size);
    return g->heap_host + start;
}

void lane_gpu_reset_heap(LaneGpu *g) { g->heap_used = 0; }

bool lane_gpu_address(LaneGpu *g, const void *host, uint64_t *address) {
    const uint8_t *p = host;
    if (p < g->heap_host || p > g->heap_host + g->heap_size) return false;
    *address = g->heap_address + (uint64_t)(p - g->heap_host);
    return true;
}

LaneGpuKernel *lane_gpu_kernel(LaneGpu *g, const uint32_t *spirv, size_t words, const char *entry,
                               uint32_t push_size, uint32_t lanes, char *err, size_t err_size) {
    if (lanes < g->info.min_lanes || lanes > g->info.max_lanes) {
        char d[64];
        snprintf(d, sizeof d, "%u to %u", g->info.min_lanes, g->info.max_lanes);
        gpu_err(err, err_size, "this GPU runs kernels with lane counts %s only", d, 0);
        return NULL;
    }
    if (push_size > g->info.max_push_constants) {
        gpu_err(err, err_size, "the kernel's parameters need more push-constant space than the GPU has (%s%d bytes)", "",
                (int)g->info.max_push_constants);
        return NULL;
    }
    LaneGpuKernel *k = calloc(1, sizeof *k);
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = words * 4, .pCode = spirv };
    VkResult r = g->vkCreateShaderModule(g->device, &smci, NULL, &k->module);
    if (r != VK_SUCCESS) { gpu_err(err, err_size, "vkCreateShaderModule failed (%s%d)", "", r); free(k); return NULL; }
    VkPushConstantRange range = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = (push_size + 3) & ~3u };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                        .pSetLayouts = &g->set_layout, .pushConstantRangeCount = push_size ? 1u : 0u,
                                        .pPushConstantRanges = &range };
    g->vkCreatePipelineLayout(g->device, &plci, NULL, &k->layout);
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = lanes };
    VkComputePipelineCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = k->layout,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &size,
                   .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = k->module, .pName = entry } };
    r = g->vkCreateComputePipelines(g->device, VK_NULL_HANDLE, 1, &cpci, NULL, &k->pipeline);
    if (r != VK_SUCCESS) {
        gpu_err(err, err_size, "vkCreateComputePipelines failed (%s%d)", "", r);
        g->vkDestroyPipelineLayout(g->device, k->layout, NULL);
        g->vkDestroyShaderModule(g->device, k->module, NULL);
        free(k);
        return NULL;
    }
    k->push_size = push_size;
    k->next = g->kernels;
    g->kernels = k;
    return k;
}

bool lane_gpu_dispatch(LaneGpu *g, LaneGpuKernel *k, const void *push, uint32_t push_size,
                       uint32_t gx, uint32_t gy, uint32_t gz, char *err, size_t err_size) {
    uint8_t padded[256] = {0};
    if (push_size > sizeof padded) { gpu_err(err, err_size, "%s", "push constants too large", 0); return false; }
    if (push_size) memcpy(padded, push, push_size);
    gpu_begin(g);
    g->vkCmdBindPipeline(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);
    g->vkCmdBindDescriptorSets(g->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k->layout, 0, 1, &g->descriptors, 0, NULL);
    if (push_size) g->vkCmdPushConstants(g->cmd, k->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (push_size + 3) & ~3u, padded);
    g->vkCmdDispatch(g->cmd, gx, gy, gz);
    return gpu_submit(g, err, err_size);
}
