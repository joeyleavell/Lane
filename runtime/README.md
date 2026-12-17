# runtime

The C runtime that Lane programs link against. It is written in C first; it may be ported into Lane later.

## cpu/ today

`lane_cpu.c`, built by `build.bat` into `bin\lane_cpu.obj` (static CRT), is linked into every executable `lane build` writes:

- `main`: checks for AVX2, sets MXCSR (FTZ and DAZ: Lane flushes f32 denormals), runs the program's `lane_main`, and prints a failure (a bounds check, an `expect`, unreachable code) as `lane run` would, exiting with 101.
- Crashes: the unhandled-exception filter prints the crashed thread's Lane frames (function and line, through dbghelp from the PDB `lane build` links: the innermost 16, then a count and the outermost 4). Every thread keeps 256 KB of stack for it, so a stack overflow is reported too.
- `std.mem` arenas on `VirtualAlloc` reserve and commit; `std.io` printing.
- Pools: worker threads started once, each pinned to one physical core (either SMT sibling), starting after the creating thread's core. Left alone, Windows tends to put two busy threads on the siblings of one preferred core.
- `cpu.dispatch` hands out chunks of workgroups (about 64 chunks per thread) through an atomic counter on its own cache line; the calling thread works too. It uses at most one thread per chunk and per 1024 lanes of work, so small dispatches stay cheap (about 7 us).
- A worker waits on its own word: it spins about 30 us after a dispatch, then sleeps in `WaitOnAddress`; the dispatcher makes a system call only to wake a sleeping one.
- A failure keeps the lowest failing workgroup: groups above it are skipped, groups below still run. So the report is the one `lane run` gives, whatever the timing.
- The gangs of a workgroup that calls `group_barrier` run as fibers (reused across workgroups): every gang runs to the barrier before any continues.
- The helpers native code calls (`lane_cpu_helpers.h`, shared with the compiler's JIT): f32 math under the default MXCSR, saturating float-to-integer conversion, bit operations.

`lane_cpu.h` is the ABI shared with the compiler: the context every native function gets (`LaneCtx`) and the dispatch descriptor.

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
- **cpu/**: a kernel variant per CPU target chosen by CPUID; unwind data for native frames; work stealing for uneven grids.
