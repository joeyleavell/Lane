# The release backend (LLVM)

Lane has two native backends, and each has one job:

| build | command | backend | for |
|---|---|---|---|
| development | `lane build` | the custom x86 backend (`compiler/native2.c`, [x86-backend.md](x86-backend.md)), no optimization passes, functions compiled in parallel | the edit-build-run loop: LaneEngine's editor builds cold in about half a second |
| release | `lane build --release` | LLVM (`compiler/llvm.c`): Lane's IR as LLVM IR, optimized by LLVM at `-O3` and compiled by its x86 code generator | shipping: the fastest scalar code (on SPMD gang code `--opt` is still faster: *Where LLVM is slower*) |

`lane build --opt` is the x86 backend with its optimization passes and inlining. It is kept,
for now, as a secondary profile (see *What happens to `--opt`* below). `--backend llvm|x86` is the
low-level switch `--release` sets (`LANE_BACKEND`, which child builds inherit).

```
lane build                    development build (x86 backend)
lane build --release          release build (LLVM)
lane build --release --target editor
lane test --native --release  every dispatch as LLVM-compiled code, compared with the interpreter
```

Release and development outputs go to the same `lane-out/<name>/` files. The backend (and the
clang that compiles release code, and `LANE_LLVM_FLAGS`) is part of each output's build key, so
switching between them rebuilds, and neither is ever taken for the other's up-to-date output.

## The toolchain

Every native build already links with LLVM's `lld-link`; release builds also run LLVM's `clang`
(on LLVM IR text, so no C front end is involved). Lane looks for one LLVM installation, in order:

1. `LANE_LLVM`: the folder of an LLVM installation, or its `bin` folder
2. `PATH` (where `lld-link.exe` is)
3. the installation the LLVM installer records in the registry (`HKLM\SOFTWARE\LLVM\LLVM`)
4. `%ProgramFiles%\LLVM` (the installer's default; `winget install LLVM.LLVM`)
5. Visual Studio's LLVM (the "C++ Clang tools for Windows" component), found with `vswhere`

`lld-link`, `clang` (and `llvm-pdbutil` for test.bat) all come from the first of these that has
`lld-link`. Without one, `lane build` says so (L0704) and how to install it; an installation without
`clang` fails only release builds, with a message naming the folder. Tested with LLVM 23.1.

## How it compiles

- **Values.** A uniform value is its LLVM type; a varying value has the same shape with every
  scalar leaf an `<8 x T>` (AVX2's gang), and masks are `<8 x i1>`. Uniform structs, tuples, arrays
  and unions larger than 64 bytes are not LLVM aggregates (LLVM handles large first-class
  aggregates very slowly: one LaneEngine function became 370,000 lines of IR): they are pointers to
  frame copies in Lane's memory layout, never written once made, passed by pointer and returned
  through a pointer the caller gives. A phi of such a value copies through a transfer slot, so phis
  that swap values work.
- **Semantics are the interpreter's**, bit for bit: integer division by zero gives 0, shifts past
  the width give 0, float min/max prefer the non-NaN operand, conversions saturate, reductions
  combine in a fixed tree order, atomics run lane by lane in lane order. No fast-math.
- **f32 flushes denormals and f64 does not**, as in the interpreter. Code runs with MXCSR in
  flush-to-zero (the runtime's context). A function that computes with f64 is `strictfp`: its
  floating-point operations are LLVM's constrained intrinsics, and MXCSR switches to the default
  mode around its f64 operations (as the x86 backend switches it), back to flush-to-zero before
  calls and returns. Its calls are not inlined; LLVM never inlines it into a function that is not.
- **Memory access.** A linear index straight into elements of the access's size is one masked
  vector load or store (from the first active lane: an inactive lane's index may have wrapped);
  anything else, a field of each element included, is a gather or scatter.
- **Libraries.** A `build.dll` exports each `@export` function's function-value code (LaneFn), as
  the x86 backend does, so a host built by either backend calls a library built by either.
  `tests/exe/library` checks all four combinations.
- **Not yet:** the built-in textures in executables (as in the x86 backend: they run under
  `lane test`), vertex and fragment stages on the CPU.

## Compile time: one module, or partitions and ThinLTO

A release build is one LLVM module, compiled by one `clang -O3` (and linked as is): the best
code, but on one thread. LaneEngine's editor is 38 MB of LLVM IR, and clang takes about 47 s on it
at any optimization level (`-O1` 32 s, `-O2` 40 s).

`LANE_LLVM_PARTS=auto` (or `=N`) compiles in partitions instead: the program's functions, in the
order code generation reached them, split into pieces of about equal size (`auto`: about one per
MB of IR, at most two per core), each compiled by its own `clang -O3 -flto=thin` at once.
`lld-link` then runs ThinLTO: it imports and inlines across partitions and generates code on
every core, and keeps each partition's result in `lane-out/<name>/lto`, so a rebuild in which a
few functions changed regenerates only their partitions. This builds the editor 4.5x faster cold
and 13x faster with the cache warm, for code that measured about 15% slower than one module's on
the collision benchmark (cross-partition inlining is not complete), so it is not the default.
`LANE_LLVM_OPT=0|1|2|3|s` sets the optimization level (3 by default); `LANE_LLVM_FLAGS` adds clang
options, `LANE_LLVM_LTO_FLAGS` lld-link options for ThinLTO.

## Debug info

Release builds have line tables and named frames: every Lane function is a `DISubprogram` named
`module.function` and every instruction has its line and column, emitted as CodeView, so
`lane-out/<name>/<name>.pdb` gives debuggers breakpoints on lines, stepping and call stacks, and
the runtime's crash report names Lane functions and lines (test.bat checks the stack-overflow
report and the PDB of a release build). Functions inlined by LLVM appear as their callers'
frames (with the callee's lines). Locals are not described in release builds; `lane build --debug`
(the development backend) is the build for inspecting variables.

## Correctness checks

- `lane test --native --release <dirs>` compiles every dispatched kernel through LLVM, exactly as a
  release build does, and runs it in the compiler against the interpreter's memory: clang writes a
  COFF object, which is loaded in process (sections copied into one executable block, relocations
  applied, unwind data registered; module variables through the test runner's table, the
  runtime's helpers from the compiler). Every buffer and texture must match the interpreter bit for
  bit, as with `lane test --native`.
- test.bat (step 9) runs it on `tests/run`, `tests/spirv` and `examples`, then builds the test
  executables, the ray tracer, the stack-overflow test, the GPU programs and `tests/exe/library`
  with `--release` and checks them as it checks development builds.

## What happens to `--opt`

`--opt` (the x86 backend's ~25 optimization passes and inlining) stays, not deleted, and for now
it is the better choice for SPMD-heavy code. Reasons:

- **Run time.** `--release` is faster on scalar (`fn`) code, which is most of LaneEngine (its
  collision benchmark: 26% faster on one thread), but slower on gang code: on Lane's bench kernels
  it is 1.1x to 4x slower than `--opt` (see the measurements and *Where LLVM is slower*).
- It is the x86 backend's own quality check: test.bat runs `lane test --native --opt`.
- It builds 13x faster than `--release` (the editor: 3.8 s against 48 s), and needs no `clang`.

Retiring it (deleting the passes) is a separate decision, for when `--release` is at least as
fast on gang code; nothing here deletes them.

## Where LLVM is slower

The x86 backend knows things about SPMD code that LLVM, given the IR this backend writes, cannot
infer, and AVX2 lacks what LLVM's general lowering would want:

- **Masks.** Varying bools are `<8 x i1>`. On AVX2 (no mask registers) LLVM carries a loop's mask
  in 16-bit lanes and converts it at every blend and compare: about 10 extra instructions per
  iteration of the Mandelbrot loop (`--opt` 16 ms, `--release` 43 ms). Writing masks as 32-bit lanes
  does not help (instcombine folds them back); every varying bool would have to be `<8 x i32>`.
- **Linear indices.** The x86 backend checks bounds and finds a contiguous access's address from
  lane 0's index. This backend does the same (`ll_lane0`) for global_id.x, local_id.x and lane_id
  plus or minus uniform values, but not through a widening conversion (`xs[i + k * s]` with a
  u64 index), where bounds checks and addresses stay 64-bit vector arithmetic.
- **Gathers.** LLVM scalarizes `masked.gather` for x86-64-v3 (it does not tune it as fast-gather);
  the x86 backend uses `vpgatherqd`. Emitting AVX2's gather intrinsics directly, or adding
  `+fast-gather`, makes LLVM 23's code generator hang (minutes of CPU on the collision benchmark):
  the gather kernel is 4x slower.
- **Per-gang overhead.** The kernel wrapper passes each gang's ids through the context in memory.

Division by a uniform divisor (a run-time multiplier, as the x86 backend does) and 32-bit compares
of u32 indices against u64 lengths are done here; they took blur from 10x to 5x and saxpy from 4x
to 2.5x slower than `--opt`.

## Measurements

2026-12-21, Ryzen 9 5900X (12 cores, 24 threads), LLVM 23.1.7, Windows 11; LaneEngine 5a6aa05
from a clean `git archive` export. Medians; runs interleaved; other sessions shared the machine.

**Correctness.** `test.bat release` passes with step 9. All 19 LaneEngine outputs, every game and
sample project (8 more, their DLLs included) build with `--release`. `lane test --native --release`
matches the interpreter bit for bit on `eng/asset` (129 dispatches) and `eng/audio` (170). The
collision benchmark's answers are identical across the three builds.

**Compile time**, the editor (118,000 lines), cold `lane build --rebuild --target editor`, wall:

| build | time |
|---|---|
| development (`lane build`) | 0.66 s |
| `--opt` | 3.8 s |
| `--release` (one module) | 48 s |
| `--release`, `LANE_LLVM_PARTS=auto`, cold | 10.7 s |
| `--release`, `LANE_LLVM_PARTS=auto`, LTO cache warm | 3.6 s |

The whole project (19 outputs, built in parallel) with `--release` and partitions took 28 s.

**Run time, LaneEngine's collision benchmark** (tools/bench/collision, 18 scenarios on Sponza),
geometric mean of each scenario's median frame time, relative to `--opt` (lower is faster):

| build | one thread | all threads |
|---|---|---|
| development | 1.73 | 1.73 |
| `--opt` | 1.00 | 1.00 |
| `--release` (one module) | 0.74 | 0.81 |
| `--release`, partitions (ThinLTO) | 0.88 | 0.90 |

One module is faster than `--opt` in every scenario but moving_rays_1k on all threads (0.19 ms
against 0.17 ms); characters (1.6x faster) and broad phase (1.4x) gain most. (Three rounds; two
more with the final compiler of this change gave 0.77 and 0.74.)

**Run time, Lane's bench kernels** (bench/lane, one round of 10 samples each), `--release` against
`--opt`: scalar code 0.4x to 1.4x (grayscale, horner and sum 2-3x faster; matmul 1.6x slower),
SIMD kernels on one thread: nbody 0.94x, matmul 1.1x, raytrace 1.2x, sum 2.1x, particles 2.2x,
saxpy 2.6x, mandelbrot 2.6x, horner 3.5x, collatz 3.5x, grayscale 3.6x, gather 4.1x, blur 5.2x;
on all threads (memory-bound, so closer): 0.9x to 3.4x. Geometric mean over all 35 cells: 1.41x.
