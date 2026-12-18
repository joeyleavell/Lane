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

Lane gets two new kinds of entry point next to `kernel`. Each is SPMD: a gang is a subgroup of vertices or of fragments.

```lane
struct Instance { xform: f32x4x4, uv_rect: f32x4, tex: u32, _pad: [3]u32 }

resources Sprites {
    instances: []const Instance,
    textures:  tex2d<f32x4>,              // the first of a bindless range
    smp:       sampler,
}

struct SpriteVaryings {
    @position clip: f32x4,                // SPIR-V BuiltIn Position
    uv:  f32x2,                           // Location 0, perspective-correct
    @flat tex: u32,                       // Location 1, not interpolated
}

pub vertex sprite_vs(res: Sprites, view: f32x4x4) -> SpriteVaryings {
    let inst = gather(res.instances, instance_id);     // instance_id, vertex_id: varying u32
    let corner = f32x2(f32(vertex_id & 1), f32(vertex_id >> 1));
    return SpriteVaryings{
        clip = view * inst.xform * f32x4(corner, 0.0, 1.0),
        uv   = inst.uv_rect.xy + corner * inst.uv_rect.zw,
        tex  = inst.tex,
    };
}

struct SpriteTargets { @target(0) color: f32x4 }

pub fragment sprite_fs(res: Sprites, view: f32x4x4, in: SpriteVaryings) -> SpriteTargets {
    let t = bitcast(tex2d<f32x4>, bitcast(u32, res.textures) + in.tex);
    let c = sample(t, res.smp, in.uv);                 // implicit derivatives: fragment only
    if (c.a < 0.01) { discard; }
    return SpriteTargets{ color = c };
}
```

Rules:

- **Parameters.** Every parameter but a fragment stage's last one is uniform and comes from the push-constant block, exactly as for kernels. The vertex and fragment stage of one pipeline take the same uniform parameters (L06xx otherwise), so one block serves both.
- **Interface.** A vertex stage returns a struct with exactly one `@position f32x4` field. Every other field becomes an output `Location`, in field order. The fragment stage's last parameter must be that same struct type, so a mismatch is a type error and not a silent garbage interpolant. Integer fields must be `@flat`. `@noperspective` is the other qualifier.
- **Built-ins.** In vertex stages: `vertex_id`, `instance_id`, `draw_id` (`DrawIndex`, for indirect draws). In fragment stages: `frag_coord: f32x4`, `front_facing: bool`, `sample_id`. All are varying.
- **Outputs.** A fragment stage returns a struct of `@target(n)` fields and at most one `@depth f32`. The formats, blending and depth test are pipeline state chosen on the host, not in the shader.
- **`discard`** is a varying return that keeps the lane as a helper (SPIR-V `OpDemoteToHelperInvocation`, core in 1.3), so derivatives stay defined for the rest of the quad.
- **Derivatives.** `ddx`, `ddy`, `fwidth` and implicit-LOD `sample` are fragment-only. Under varying control flow they are a compile error, because the quad's other lanes may be off. Compute them before the branch, or use `sample_grad` / `sample_lod`. This keeps the "nothing is undefined" tenet.
- **Memory.** Slices and pointers through device addresses, gathers spelled out (`vertex_id` in an indexed draw is an arbitrary index), bindless textures: all as in kernels. Fragment stages may write storage buffers with atomics (order-independent effects, counters).
- **Lane count.** Vulkan can fix the subgroup size for compute, task and mesh stages, and for others only if the device lists them in `requiredSubgroupSizeStages`, which is uncommon. So inside `vertex` and `fragment`, `lane_count` is not a compile-time constant: cross-lane operations still work, but code that needs a constant `lane_count` (array sizes, `static_assert`) is refused there.
- **Pipelines from the host.** `gpu.spirv(sprite_vs)` and `gpu.spirv(sprite_fs)` give each stage's module, `gpu.stage_info(fs)` gives its targets and depth output, and `gpu.push_constants(sprite_vs, args...)` is checked against the shared parameters. `gpu.check_pipeline(sprite_vs, sprite_fs)` is a compile-time check that the pair links. The engine creates the `VkPipeline` itself through `std.vk` with dynamic rendering (no render passes).
- **SPIR-V.** Execution models `Vertex` and `Fragment`, `OriginUpperLeft`, `Location` / `Flat` / `NoPerspective` decorations, `BuiltIn` variables for the built-ins, `Input`/`Output` storage classes for the interface. `lane spirv` writes one module per stage with reflection JSON (interface locations and types, targets, push-constant layout).
- **On the CPU.** The interpreter and native code run stages through a small reference rasterizer written in Lane (`std.raster`): vertex stage over the vertex range, clip, bin triangles into tiles, rasterize with the top-left fill rule, shade fragments in 2x2 quads so derivatives work. `lane test` can then test shaders. Results are compared with the GPU by image difference, not bit for bit, since rasterization precision is implementation-defined. This comes after the GPU path works.

### sim

- **Tables.** The game declares its tables explicitly: `struct Bodies { pos: []f32x3, vel: []f32x3, radius: []f32, alive: []u1, count: u32 }`. No runtime reflection and no generic ECS; a system is a kernel that takes the columns it uses. Removing a row swaps the last row in and updates the handle table.
- **Physics.** Broadphase as a spatial hash: hash each body's cell, radix sort by cell (a Lane kernel), find cell ranges. Narrowphase for spheres, capsules and AABBs. A position-based solver with graph colouring, so each colour is one parallel dispatch. All of it CPU and GPU.
- **Animation.** Later: skinning as a kernel over vertices, sampling baked clips.

### tools

- **Baker.** A Lane executable that reads source assets and writes engine formats: images as raw RGBA8 with a small header (TGA/QOI decoders first, PNG once deflate exists), meshes as indexed `f32x3` positions plus attributes, quantized and clustered, sounds as 16-bit PCM from WAV. Game files are loaded with `fs.read_file` into the level arena and used in place.
- **Editor.** Not soon. FastIDE already speaks Lane; an in-game immediate-mode inspector (entity tables as rows, profiler, console) covers most needs.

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

0. **`vertex` and `fragment` stages**, as described in "Graphics stages" above: parsing and checking, lowering, SPIR-V generation with the interface and built-ins, reflection, `gpu.spirv` / `gpu.stage_info` / `gpu.push_constants` / `gpu.check_pipeline`, and a GPU test that draws a triangle offscreen and reads the image back. The CPU rasterizer (`std.raster`) comes later.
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
