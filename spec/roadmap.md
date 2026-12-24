# Roadmap

Milestones are ordered so that each one produces something that runs.

## M0: Design (now)
- [x] Repository and layout
- [x] Spec draft 0
- [x] SKILL.md
- [x] Example programs: the code we want to write
- [x] C bootstrap skeleton that builds with `build.bat`

## M1: Front end
- [x] Lexer and parser for the whole grammar, with an arena-allocated SoA syntax tree
- [x] `lane parse` tree dump; `lane check --expect` diagnostic tests (`tests/`)
- [x] Name resolution: modules are directories, lazy declaration resolution, import cycles
- [x] Type checking: widths, conversions, `bits`, uniformity inference, access patterns, kernels, generics
- [x] Structured diagnostics (`--json`, source order) and `lane check` over modules; `tests/check`
- [x] std stubs (`mem`, `cpu`, `gpu`, `reduce`, `build`) so every example checks
- [x] Module interfaces (hashed `pub` signatures) for incremental re-checking in the `lane build` manifest pass
- Target: a 1M lines/sec front end on one core, with files parsed in parallel
  (today, release build: checking about 800k lines/s, but opening many small files dominates;
  the lexer's keyword and punctuation lookups are the next hot spot)

## M2: IR and interpreter
- [x] SSA IR with native masks and lanes (`spec/ir.md`), built on the fly while lowering; `lane ir`
- [x] Interpreter for `test` blocks: `lane test` runs each test at lane counts 4, 8, 16, 64;
      `std.mem` arenas and `cpu.dispatch` work; `tests/run` covers integer, bit, SPMD and value semantics
- [x] Compile-time evaluation in the interpreter: constants, array lengths, bit bounds, comptime arguments,
      enum/case values, static_assert; callees lowered on demand; fuel limit; lane-count independence check
- [x] `project.lane`: `lane build` evaluates and validates the manifest and checks the outputs; `lane eval` prints constants
- [x] Per-output content checks for executables and SPIR-V in `lane build`; `--rebuild` forces regeneration
- Workgroups with more than one gang (`group_barrier` needs gangs to run as coroutines)
- [x] `lane explain`: per line uniformity, IR ops, masking, memory patterns, cross-lane ops, control-flow notes; `--json`; `--expect` tests

## M3: SPIR-V backend + C runtime
- [x] Generates SPIR-V directly (structured control flow recorded by lowering, no regalloc); `lane spirv`;
      `lane build` writes `build.spirv` outputs; every test kernel passes `spirv-val` at lane counts 4, 32, 64
- [x] Reflection JSON (push-constant layout, workgroup size, lane count)
- [x] Textures and samplers: bindless descriptor arrays, `gpu.texture1d/2d/3d`, `gpu.sampler`, load/store/sample_lod; compare (shadow) samplers with sample_cmp/sample_cmp_lod, and gather4/gather4_cmp
      in the interpreter, SPIR-V and `runtime/gpu`; compared on the GPU like buffers
- Cube textures and mip levels; local arrays in GPU code; GPU bounds checks in debug builds
- [x] `runtime/gpu`, first part: Vulkan loaded at run time, device with the required features, device-address heap,
      pipelines with a required subgroup size, synchronous dispatch
- [x] `lane test --gpu`: every dispatch runs in the interpreter and on the GPU and must match (exact, or 1e-3 for
      float division/sqrt/transcendentals); tests/spirv and the examples pass on an RX 7900 XTX at 32 and 64 lanes
- [x] `group_barrier` with several gangs per workgroup in the interpreter (gangs run as fibers), so barrier
      kernels are compared on the GPU too
- A correctly rounded f32 division on the GPU
- Generated C headers
- `runtime/gpu`: Vulkan 1.3, bindless, a few large memory blocks, static frame graph, timeline semaphores
- [x] `tools/vkgen`: `std.vk` generated from vk.xml (1.0-1.3 core, surface, swapchain, win32 surface); every
      struct's layout checked against C
- [x] Explicit Vulkan from Lane: `gpu.spirv` (SPIR-V built into the program), `gpu.kernel_info`,
      `gpu.push_constants` (checked against the kernel), `gpu.Buffer`; the ray tracer renders through it (`--gpu`)
- Element-typed device buffers; extension functions through function-pointer values
- [x] `std.gpu`, the GPU library, in Lane over `std.vk`: a device with what Lane code needs, handle-checked buffers, images,
      samplers, compute and graphics pipelines (one bindless layout), commands, barriers, timelines, timestamps, Win32
      swapchains; replaces the built-in frame-graph stubs; `tests/exe/gpu_api`, `examples/particles` (GPU and CPU agree bit for bit)
- [x] `vertex` and `fragment` stages (spec §9.4): interface structs with `@position`, `@flat`, `@noperspective`, `@target(n)`,
      `@depth`; stage built-ins; `discard` as demote; `ddx`/`ddy`/`fwidth` and implicit-level `sample`; SPIR-V Vertex and Fragment
      modules; `gpu.stage_info`, `gpu.check_pipeline`; `tests/exe/gpu_stages` draws and checks every feature on the GPU
- [x] Ray queries (spec §9.5): `accel`, `gpu.trace`, `gpu.occluded` and the `gpu.ray_query` loop in kernels and stages; acceleration
      structures in `std.gpu` (build, refit, compaction, instances written by the GPU); optional on the device; `tests/exe/gpu_rays`
- Stages on the CPU (a reference rasterizer for `lane test`); mesh and task stages
- A frame-graph library over `std.gpu` (barriers computed once); a compute-only queue; debug labels (needs function-pointer values)
- **Milestone demo:** a C host dispatching Lane kernels on the GPU

## M4: x86-64 backend
- [x] First AVX2 code generator (`compiler/x86.c`, `native*.c`): lane count 8, every value in a frame slot, AVX2 for
      32-bit element-wise operations and per-lane scalar code for the rest; JIT into executable memory
- [x] `lane test --native`: every dispatch runs in the interpreter and as native code and must match bit for bit;
      tests/run, tests/spirv and the examples pass (about 10x the interpreter's speed so far)
- [x] f64 in native code (default MXCSR around f64 instructions; f32 keeps FTZ/DAZ), module variables and constants
- Extern functions and `cpu.dispatch` inside native code (L0701)
- [x] Executables: `lane build` compiles `main` and what it reaches to a COFF `.obj`, linked by `lld-link` with
      `runtime/cpu` (entry, arenas, `std.io`, helpers); module variables start with build-time values; failures print
      what `lane run` prints; tests/exe and examples/stats print exactly what `lane run` prints
- [x] CPU `dispatch` thread pool; `group_shared` and barriers with gangs as fibers
- [x] C functions from DLLs (`@link`) in executables and `lane run` (a generic Win64 call in the interpreter);
      extern calls with up to 20 arguments
- Textures in executables
- [x] Unwind data (`.pdata`/`.xdata`) for native frames; CodeView debug info (functions, lines) and a PDB per executable;
      crash reports with a Lane backtrace
- [x] Local variables in debug info: types (memory and slot layouts, varying as lanes), locations over register and
      slot ranges from a dataflow over named locals' assignments; `lane build --debug` keeps them all in slots
- Lexical scopes (S_BLOCK32) for shadowed locals; module variables in the debug info
- Instruction selection: SSE4.2 and AVX-512/AVX10 after AVX2
- [x] Linear-scan register allocation (ymm8-15 for varying 32-bit leaves, callee-saved GPRs for uniform integers)
      and AVX2 paths for f32 math, conversions and mask queries: a Mandelbrot loop runs 5.7x faster than with slots only
- [x] Contiguous loads and stores as masked vector moves, vector bounds checks, VEX-only encoding, runtime gang
      setup with 32-byte stores: a single-threaded axpy over 4M elements went from 75 ms to 7 ms per dispatch
- [x] Gathers (`vpgatherqd`/`vpgatherqq`), scatters lane by lane from a vector spill, varying address arithmetic
      in vectors; unwind data for every native function (JIT and executables), so faults are reported
- [x] Pool scaling: chunked work, cache-line separated counters, spin-then-sleep workers, one physical core per
      worker, threads by dispatch size, deterministic failure reports; on a 12-core Ryzen 9 5900X a Mandelbrot
      dispatch runs 10.5x faster on 12 threads (12.7x on 24), axpy reaches about 35 GB/s (`examples/scaling`)
- Loads of 1- and 2-byte elements and bools; gathers of multi-leaf values; uniform floats in xmm registers
- Multiple ISAs per binary with CPUID patching at load
- **Milestone demo:** the same kernel dispatched on the CPU and the GPU, with identical results

## From the first real program (examples/raytracer)
- [x] Float constants lowered as immediates (they were module-variable loads, and failed on the GPU)
- [x] `std.str`: an arena-backed builder, number formatting (C's %g/%f, nan/inf spelled out) and parsing (strtod,
      correctly rounded, whole-text only), `equal`, `find`, `trim`, `split`, `lines`, `words`; the ray tracer uses it
- [x] Slice, array and pointer types as arguments (`mem.alloc(a, []const u8, n)` did not parse)
- [x] Character literals: `'a'` and escapes, integer constants, ASCII only (L0006 otherwise)
- [x] For C and Vulkan: `type` aliases, `null`, `*void`, field defaults, `..` in struct literals, `s.ptr`,
      NUL-terminated string literals; a struct can point to itself; values of more than 256 register-sized parts
- Integer loop counters take the range's type only from a typed bound (`0..8` is i32, so `b[at + i]` needs a
  conversion when `at` is u64)
- Large aggregates (Vulkan's property structs) are copied part by part in native code; keep them in memory

## From the benchmark matrix (bench/)
- [x] `bench/run.py`: six kernels in Lane, C (scalar, auto-vectorized, AVX2 intrinsics) and GLSL, on one CPU
      thread, all cores and the GPU, every result checked equal; `bench/results.md`
- [x] `cpu.dispatch` runs on the pool it is given (it used the last pool created)
- [x] Contiguous loads and stores whose unsigned index wraps in an inactive lane (they crashed)
- [x] `bench/tools/profile.py`: a sampling profiler that names samples by Lane line (PDB) and address
- [x] x86, first pass: a kernel runs its workgroup's gangs in one call (parameters loaded once), plain moves when
      every lane is on, scalar bounds checks for contiguous indices, three-operand AVX on allocated registers,
      ymm6-15 allocated, constants in registers, no slots kept for cold failure code, vector u32 `/` and `%`,
      vector 64-bit add/sub/bit operations: Lane / best C went from 2.3-39x to 1.8-15x (bench/README.md)
- [x] x86, second backend started (`compiler/native2.c`, spec/x86-backend.md): MIR on virtual registers, linear
      scan with density-weighted spills, per-function fallback to the first backend; covers the benchmark kernels
      and the ray tracer's hot path
- [x] x86, second backend complete: every function of the tests, examples and bench (159, `main` and std included)
      compiles through it, bit-exact with the interpreter
- [x] x86: locals in the debug info from the second backend (registers, spill slots, pieces; `--debug` keeps every
      local in its own slot), checked in lldb; the first backend removed (about 3,000 lines)
- [x] x86 code quality, first round: live ranges with holes and copy coalescing, value numbering, lane 0 indices
      for contiguous accesses, folded spill loads, one gather instruction; `lane test --native` now runs kernels'
      gang loops (it found a bug the allocator exposed); blur 8.7x -> 5.2x of AVX2 C, Mandelbrot 1.40x
- [x] x86 code quality, second round: value numbering over the dominator tree, gang-loop hoisting, inlining of
      small same-unit functions (native only): the ray tracer 0.96x of C (faster), blur 5.6x
- [x] x86: reassociation of and/or/xor chains (found with bench/tools/loopshape.c), loop rotation, commutative
      operands folded from memory: Mandelbrot 1.39x -> 1.27x of AVX2 C
- [x] x86: linear indices divided by a uniform u32 with one multiply (Lemire), `f32x4` elements by transposes,
      slow paths moved after the function: Mandelbrot 1.24x of AVX2 C, the ray tracer 0.9x, blur 13.2 -> 8.9 ms
- [x] x86: one compare per contiguous load (bounds, wrap and mask folded into lane 0 + 7 < min(length, range),
      fused with the bounds check before it), `i / w` and `i % w` from one instruction: blur 8.9 -> 7.6 ms
- [x] x86: spill weights from natural loops (cold blocks returning to the middle counted as loops) and from the
      positions a value is live, not its hull: blur 7.6 -> 6.3 ms, the ray tracer 0.83x -> 0.67x, Mandelbrot 1.18x
- [x] x86: one guard for contiguous loads at constant offsets from one index (blur's nine loads: three guards, no
      index arithmetic); blur's time did not move: it is now mostly per-workgroup cost
- [x] x86 and runtime/cpu: workgroups chained in one call (1-D workgroups of whole gangs, no barriers or shared
      memory): blur 1T 7.5 -> 5.6 ms side by side, its per-workgroup cost (40%) gone
- [x] x86: `global_id.x / w` and `% w` stepped from gang to gang (no multiply): Mandelbrot 2% faster, blur unchanged
      (its carried quotient and remainder spill)
- [x] x86 scalar code: compare-and-branch fusion, jump threading of && chains, immediates, float constant folding,
      LICM in every loop (speculating cheap ops), bounds facts, loop versioning, load folding, block merging, 64-byte
      loop alignment, rbp allocatable, trip-count loop weights, liveness DCE; kernels: group guards as one compare
      with hot copies after them, a latch that updates only the ids read
- [x] bench: six more cases (matmul, nbody, collatz, grayscale, particles, horner) and compile times in the matrix
      (`LANE_TIME`, an optimized lane.exe, a 20-copy corpus, against clang-cl and glslangValidator)
- [x] x86: arrays of small structs by 4x4 transposes; no select for a local updated under the mask it was declared
      under; uniform loops keep their entry mask (no mask phi); versioning on masked checks and on a lane being on;
      if-conversion to cmov; 32-bit forms of u32 arithmetic; lea for x3/x5/x9; immediate vector shifts; broadcast
      loads folded
- x86, next: loop unrolling (clang unrolls scalar saxpy and sum 2x-4x), unswitching (blur's row test), strength
  reduction of addresses, registers for hot code over rarely run paths; the sum kernel's column walk (a Lane
  formulation with C's row order)
- [x] Floats: `a * b + c` is one fused multiply-add on every target, by the language's rule (interpreter fmaf,
      x86 FMA3, SPIR-V Fma), and `dot` a fused chain: nbody on the GPU 1.24x -> 1.05x of GLSL; the C bench mirrors
      the rule so checksums stay equal. Next: `fast { }` / `@fast` scopes (reassociation) once an optimization uses them
- Compile time: the link (lld-link, a process, and its PDB: about 150 ms of a 220 ms build) done in process
- [x] GPU: varying control flow as branches instead of masks, in kernels and stages, and votes that only skip work
      dropped (`compiler/simt.c`): the ray tracer 1.35x -> 1.08x of GLSL; LaneEngine's Sponza GPU frame 6-13% shorter, 22-25% with fog and
      screen-space effects
- GPU: the ray tracer's last 8% is the exact float rules: GLSL held to them (`precise`) is 9% slower than Lane. A
  `fast { }` scope would give it back. Mandelbrot's 1.2x is where the driver places its loop (320 bytes into the
  code, across a 128-byte cache line; the same loop at 256 or 384 is at parity)
- **Open: lanes that `continue`, under masks.** They should be back in the next iteration (spec/ir.md), but the masked
  lowering (interpreter, x86, masked GPU code) loses them when an inner loop follows in the body (`v_cont` is one
  variable for all loops), and takes them along when all lanes that are left `break` or `return`. GPU branches bring them
  back, so kernels can differ from the interpreter; stages and kernels with barriers stay masked there
  (`IrFunc.continue_lost`). LaneEngine's `ssr/temporal.lane` never tries its second candidate because of it
- A uniform local counted before a varying `break` in a loop stays uniform, so a lane that left has the later
  iterations' count too; assigned after the `break`, the same local is varying
- LLVM (`--release`): minus a denormal f32 is not flushed to zero, as everywhere else
- GPU: `min` and `max` of +0 and -0, and of denormal operands, can differ from the CPU (no `SignedZeroInfNanPreserve`)
- Contiguity through loop-carried indices (`at += stride` needs `gather`; `k * stride + i` works)
- `u32(x)` of an `i32` is refused (sign change: `bitcast` only); `var (a, b) = f();` does not parse

## M5: Tooling
- `lane serve` daemon: build cache, LSP, hot reload
- FastIDE integration
- CodeView/PDB debug info; `NonSemantic.Shader.DebugInfo.100` for RenderDoc

## Later
- The graphics runtime ported into Lane
- Other CPU targets (AArch64 NEON/SVE) and operating systems
