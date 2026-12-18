# A game engine in Lane: prototype and architecture (draft)

This is a proposal for a small game engine written in Lane, with almost no external libraries. It assumes the compiler as it is today: AVX2 executables, SPIR-V compute kernels, `std.vk`, C functions from DLLs, comptime generic functions and arenas.

## What makes it a Lane engine

These are the things to design around, because a C++ engine cannot easily do them.

1. **One program on two devices.** Every system that touches many things at once (particles, culling, skinning, physics) is a `kernel`. It runs through `cpu.dispatch` or on the GPU with the same results. Shaders are Lane too: `vertex` and `fragment` stages sit next to the kernels and share their structs, functions and resources. A CPU rasterizer that runs those same stages (see "Graphics stages") gives shader unit tests and a frame on a machine with no GPU.
2. **Data-oriented by default.** Structs have C layout and are identical on the host and the GPU, so the simulation's memory *is* the GPU's memory. Entities are rows of SoA tables, and systems are kernels over columns.
3. **Allocate up front.** Arenas map directly onto engine lifetimes: a persistent arena, a level arena and two frame arenas. No hot function allocates.
4. **Defined arithmetic.** Nothing is UB and there is no implicit fast-math, so a CPU simulation is deterministic across machines. Lockstep networking and replays come almost for free if the simulation stays on the CPU path.

## Dependencies

| Need | Use | External? |
|---|---|---|
| Window and input | Win32 (`user32`, `kernel32`) through `@link` | OS only |
| GPU | Vulkan 1.3 through `std.vk` | OS driver only |
| CPU presentation fallback | GDI `StretchDIBits` (`gdi32`) | OS only |
| Gamepads | XInput (`xinput1_4`, plain C functions) | OS only |
| Audio | `waveOut` (`winmm`) first; WASAPI once COM can be called (see below) | OS only |
| Images, meshes, fonts, sound files | our own baked formats, written by Lane tools | none |

No third-party code. Asset decoders (PNG's deflate, glTF's JSON, TrueType) are written in Lane when they are needed, and run in the offline baker, not the game.

## Layers

```
game/            the game: tables, systems, rules           (imports eng.*)
eng/sim          entity tables, handles, physics, animation
eng/render       compute renderer: 2D sprites, then a 3D visibility buffer
eng/gfx          thin Vulkan layer: device, swapchain, heap, bindless, frames in flight
eng/core         arenas by lifetime, containers, math, log, profiler, job graph
eng/platform     window, input, time, files, audio, threads
tools/bake       asset baker (an ordinary Lane executable)
```

Each box is a module (a directory). The import DAG goes strictly downwards.

### platform

- **Window.** `RegisterClassExW` needs a `WNDPROC`, and Lane has no function-pointer values yet. Until it does, register the class with `DefWindowProcW`'s address (from `GetProcAddress`), and handle input in the message loop: keyboard, mouse, `WM_CHAR` and `WM_INPUT` are posted messages, so `PeekMessageW` sees them before `DispatchMessageW`. Size changes are read each frame with `GetClientRect`, and closing is detected with `IsWindow`. This is enough for a prototype; resizing during a modal drag stalls, which a real window procedure fixes later.
- **Input.** A per-frame `Input` struct: key bitsets for down / pressed / released (`[256]u1` packs nicely), mouse position and deltas from raw input, text typed this frame, gamepad state from `XInputGetState`.
- **Time.** `time.now_ns()`; a fixed simulation step with an accumulator and interpolation for rendering.
- **Audio.** `waveOutOpen` with `CALLBACK_NULL`, a ring of 3-4 buffers, refilled when `WHDR_DONE` is set. A mixer kernel mixes voices into the next buffer (SPMD over samples). Latency is about 30-60 ms, which is fine for a prototype.
- **Threads.** `cpu.Pool` for kernels. A main thread and the pool are enough at first.

### core

- **Memory.** `Mem { persistent, level, frame: [2]Arena }`. The frame arena is reset at the start of each frame; data that must survive one frame (for the renderer, a frame behind) goes in the other half.
- **Containers.** Lane has generic functions but no generic structs, so containers are slices plus counts, with comptime-typed helper functions: `push(comptime T, items: []T, count: *u32, v: T)`. Fixed capacities from the level's budget. A flat open-addressing hash map over `u64` keys covers asset lookup.
- **Handles.** `packed struct Handle : u32 { index: u24, generation: u8 }` with a free list, so tables can refer to rows without pointers (and the GPU can follow them).
- **Math.** `f32x3`, `f32x4x4` are built in. Add: quaternions, `look_at` / `perspective`, frustum planes, AABB and sphere tests, a fast integer hash and a PCG random generator. All `spmd fn`, so kernels and host code share them.
- **Jobs.** Without function pointers, a job is an `enum` plus a `switch`: the frame is a fixed graph of steps (`input → simulate → cull → render → present`), most of them a single `cpu.dispatch` or GPU dispatch. This is cheaper and easier to profile than a general task system, and enough for a long time.
- **Profiler.** Named scopes record `time.now_ns()` pairs into a frame arena ring; GPU timestamps from a Vulkan query pool. Drawn by the debug overlay.

### gfx

The engine talks to Vulkan directly through `std.vk`, as `examples/raytracer/vulkan.lane` does. It can become the roadmap's "frame-graph library over `std.vk`".

- Instance, device with the Lane kernel features, one queue, a timeline semaphore, two frames in flight.
- Memory: one device-local block and one host-visible upload ring, sub-allocated linearly per lifetime. Buffers by device address (Lane's resources are bindless already).
- Pipelines: one compute pipeline per kernel from `gpu.spirv(k)` and `gpu.kernel_info(k)`, and one graphics pipeline per vertex/fragment pair plus its state (target formats, blend, depth, cull), with dynamic rendering. Push constants come from `gpu.push_constants(...)`, so every dispatch and draw is checked against its signature at compile time.
- Render targets: images in the device-local block, created from a fixed per-resolution description (color HDR, depth, visibility ids), recreated on resize.
- Presentation: the final kernel or pass writes the swapchain image (or blits into it) and presents. Before graphics stages exist, P0 writes a `[]u32` framebuffer buffer and copies it in with `vkCmdCopyBufferToImage`.
- CPU backend: kernels through `cpu.dispatch` into host memory, shown with `StretchDIBits`. Graphics stages join it once `std.raster` exists. It is the reference the GPU output is compared against.

### render

Hardware rasterization through Lane `vertex` and `fragment` stages, with compute kernels for everything around it. GPU-driven from the start: the CPU uploads instance data and issues a handful of indirect draws.

1. **2D first.** Sprites, lines and glyphs are instanced quads: one vertex stage that pulls the instance by `instance_id` and expands the quad from `vertex_id`, one fragment stage that samples a bindless texture. Text uses a glyph atlas; the first one is an 8x8 bitmap font held in a `const` table computed at compile time.
2. **3D: geometry in one buffer.** All meshes live in one vertex buffer and one index buffer (vertex pulling, so there is no vertex-input state). Kernels cull instances (frustum, then Hi-Z occlusion from last frame's depth), then write `VkDrawIndexedIndirectCommand`s and a count for `vkCmdDrawIndexedIndirectCount`. Materials are indices into bindless tables.
3. **Shading: a visibility buffer.** A depth prepass whose fragment stage writes `instance id | triangle id` to a `u32x2` target. A resolve kernel rebuilds attributes from the ids and shades with clustered lights (a kernel bins lights into froxels). This keeps fragment stages tiny and puts shading in kernels, which also run on the CPU. A classic forward path is there for transparent things.
4. **Post.** Tone mapping, bloom and TAA are kernels.
5. **Debug draw.** Immediate-mode lines, boxes and text from anywhere, gathered into a frame-arena buffer and drawn last as lines and quads.
6. **Later:** mesh and task stages (`VK_EXT_mesh_shader`) for cluster culling on the GPU. They are compute-shaped, so they fit Lane's workgroup model better than vertex stages do.

### Graphics stages (language work)

Done: see Lane's spec §9.4. What changed from the first design: the fragment input is named `input` (`in` is a keyword); derivatives and implicit-level `sample` work under varying control flow too, because Lane keeps every lane of a gang running; and `any`/`all`/`none` are allowed in stages, since they do not depend on the gang size. A CPU rasterizer that runs stages (`std.raster`) is still to come.

## Prototype milestones

Each one runs.

| | Milestone | Proves |
|---|---|---|
| P0 | A window; a kernel fills a `[]u32` framebuffer with an animated pattern; presented through Vulkan **and** through GDI from the CPU, switchable with a key | platform, gfx, one kernel on both devices |
| P1 | A triangle, then textured sprites and text, from Lane `vertex`/`fragment` stages; fixed-step loop, input, a beep through `waveOut` | graphics stages end to end, the frame's structure |
| P2 | A small game: a top-down arena with 100k bodies (the particles example grown up), collisions through the spatial hash, a profiler overlay | sim tables, physics, instanced drawing at scale |
| P3 | 3D: a camera, baked meshes, GPU culling and indirect draws, the visibility buffer and clustered lights | the 3D renderer and the baker |
| P4 | Hot reload of kernels, stages and game code; replays from recorded input; `std.raster` on the CPU | iteration speed, determinism, shader tests |

P0 needs nothing the compiler lacks today. P1 needs graphics stages (below), which can be built at the same time as P0.

## What the language and compiler need

In order of how soon the engine hits them.

0. ~~`vertex` and `fragment` stages~~: done (spec §9.4). The CPU rasterizer (`std.raster`) comes later.
1. **Libraries (dependencies) in `project.lane`.** Today `std.*` resolves to the std root and every other import to the project root, so an engine in its own repository cannot be imported by a game. Proposal:
   ```lane
   pub const project = build.Project{
       name = "arena",
       deps = [build.dep("eng", "../LaneEngine/eng")],   // `import eng.gfx;` -> ../LaneEngine/eng/gfx
       outputs = [build.exe("arena", "game"), build.spirv("arena-gpu", "game")],
       cpu_targets = [build.avx2],
       gpu_lane_count = 32,
   };
   ```
   Libraries are shared as **source**: generics are instantiated per program, small functions inline across modules, kernels are compiled per CPU target and lane count, and the front end is fast enough that source is the right unit. The content-addressed cache (hashed `pub` interfaces) keeps it from costing build time. A dependency's own `project.lane` may name its dependencies, so the DAG resolves recursively; two different paths for one name is an error. A lock file is not needed while dependencies are local paths; a git URL plus commit hash can come later.
2. **Function-pointer values in `fn` code** (the spec's open question). Needed for a real `WNDPROC`, every COM interface (WASAPI, XAudio2, DXGI), `vkGetDeviceProcAddr` extension functions, and C callbacks. `@export` functions already exist; what is missing is a type like `fn(u32) -> u32` that can be stored, passed to C and called. Still banned in SPMD code.
3. **`build.dll` / `build.lib` outputs.** A DLL of `@export` functions gives game-code hot reload (the engine host keeps the state in its arenas, the game DLL is reloaded) and lets C programs use Lane libraries.
4. **Textures in executables**, then storage images in `std.gpu`, so the renderer can stop using a buffer as a framebuffer and sample textures.
5. **Generic structs** (`comptime` type parameters on structs, or functions that return types) for containers. Workable without, but containers stay clumsy.
6. **Indirect-draw structs and 64-bit atomics** on both targets, for GPU culling and counters.
7. **Hot reload** through `lane serve`: rebuild SPIR-V and native code for a changed module and swap pipelines and function tables between frames.
8. **Embedding files at build time** (`@embed("font.bin")`) with the file's hash in the cache key, so a build still depends only on what it names.
9. **Mesh and task stages**, after vertex and fragment, for GPU cluster culling.

## Repository

The engine is its own repository next to Lane (`LaneEngine/`: `eng/`, `tools/`, `samples/`), using item 1 to be imported by games. Until item 1 exists, a sample game can live in the engine repository, where imports resolve against its project root.
