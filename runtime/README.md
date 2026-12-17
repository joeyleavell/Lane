# runtime

The C runtime that Lane programs link against. It is written in C first so GPU kernels can run from a C host before the x86 backend exists (roadmap M3). It may be ported into Lane later.

## gpu/ today

`lane_gpu.h` / `lane_gpu.c`: a small compute layer, used by `lane test --gpu`:

- Vulkan is loaded at run time from `vulkan-1.dll`. It picks a Vulkan 1.3 device (a discrete GPU if there is one) and checks the features the SPIR-V backend needs, naming any that are missing.
- One host-visible, coherent heap (device-local too when the GPU offers it) whose memory has device addresses. `lane_gpu_address` turns a host pointer inside it into the address a kernel uses.
- Pipelines are built from the compiler's SPIR-V with a required subgroup size (the lane count) and full subgroups. Each kernel has one push-constant range.
- Dispatches are synchronous: the kernel runs, then its writes are made visible to the host.
- Textures and samplers sit in one bindless descriptor set: sampled images, storage images and samplers are runtime arrays at bindings 0, 1 and 2 of set 0, and every kernel's pipeline layout includes it. Images stay in `GENERAL` layout. Texels move through a host-visible staging buffer.

The compiler builds it in when the Vulkan SDK headers are present (`VULKAN_SDK`), and links nothing.

Planned modules:

- **gpu/**
  - Vulkan 1.3, loaded at runtime through `vkGetInstanceProcAddr`, with no link-time dependency on `vulkan-1.lib`.
  - A few large `VkDeviceMemory` blocks, sub-allocated linearly, plus per-frame ring arenas for uploads.
  - Bindless: one global pipeline layout, one descriptor heap for images and samplers, and buffers reached by device address through push constants.
  - A static frame graph: passes and their accesses are declared once at setup, and barriers are computed then, not every frame.
  - Timeline semaphores, with explicit async compute and transfer queues.
  - Presentation with a fallback when `VK_KHR_present_wait` is missing (the AMD driver lacks it).
  - Hot reload: swap pipelines at a frame boundary when the build daemon delivers new SPIR-V.
- **cpu/**: the thread pool behind `cpu.dispatch`; emulation of workgroups, `group_shared` and barriers; FTZ/DAZ set on worker threads.
- **mem/**: arenas built on `VirtualAlloc` reserve and commit.
