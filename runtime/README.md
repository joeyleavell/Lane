# runtime

The C runtime that Lane programs link against. It is written in C first so GPU kernels can run from a C host before the x86 backend exists (roadmap M3). It may be ported into Lane later.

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
