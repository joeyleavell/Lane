# bench

The benchmark matrix: the same twelve kernels in Lane, C, ISPC and GLSL, on the CPU
(x86-64, AVX2) and the GPU (Vulkan), with checks that every implementation
computed the same thing. The latest runtime numbers (`p50 / p99` plus `min / p50 / p90 / p99`
detail) are in [results.md](results.md), the separate build-time matrix is in
[build_results.md](build_results.md), and the untested-territory holdout suite is in
[holdout/](holdout/) ([holdout/results.md](holdout/results.md)).

```
python bench/run.py                 # builds everything, runs 5 rounds, writes results.md + build_results.md
python bench/run.py --no-gpu        # CPU only
python bench/run.py --build-only    # build-time matrix only (add --laneengine DIR if not a sibling)
python bench/holdout/run.py         # cold holdout suite (7 untested workloads)
```

It needs `lane.exe` (build.bat), clang-cl (LLVM) and, for the GPU, the Vulkan
SDK (`VULKAN_SDK`) and a GPU with resizable BAR.

Compile time is measured too (results.md's last section): an optimized
lane.exe, built into `out/lanec`, builds this project and a corpus of 20
renamed copies of it (`tools/corpus.py`), phase by phase (`LANE_TIME=1 lane
build` prints `T lines .. front .. codegen .. object .. link .. spirv ..
total ..`), next to clang-cl -O2/-O0 on the same C and glslangValidator on
the same GLSL.

To see where a Lane kernel's time goes:

```
python bench/tools/profile.py saxpy     # any kernel (sum, mandelbrot, gather, blur, raytrace, matmul, nbody,
                                        # collatz, grayscale, particles, horner), or saxpy-scalar, sum-scalar,
                                        # mandelbrot-scalar, gather-scalar, blur-scalar
```

It runs the kernel alone on one thread (`bench.exe profile <kernel>`) under
`tools/sample.c`, which samples the thread's instruction pointer every 250 us,
then names the samples by Lane line and address through the PDB
(llvm-symbolizer). Disassemble the hot addresses with
`llvm-objdump -d --start-address=... bench/lane/lane-out/bench/bench.exe`.

## What is compared

| Column | What it is |
|---|---|
| C scalar | `c/plain.c`, clang-cl `/O2 /arch:AVX2`, auto-vectorization off |
| C auto-vec | the same C, auto-vectorized |
| C AVX2 | `c/avx2.c`: intrinsics written by hand (not for the ray tracer) |
| Lane `fn` | `lane/scalar.lane`: plain `fn` code, one value at a time (not for the ray tracer: a `fn` cannot call its `spmd fn`s) |
| Lane kernel 1T | `lane/kernels.lane` through `cpu.dispatch` on a pool of one thread |
| Lane kernel all cores | the same on a thread per core, for reference (C has no threaded column) |
| GLSL | `glsl/*.comp` through glslangValidator |
| Lane (GPU) | the Lane kernel's SPIR-V (`lane build`, `gpu_lane_count` 32) |

Rules that keep it fair:

- **The same computation.** Every implementation does the same float
  operations in the same order, and C is built with `-ffp-contract=off` (no
  fused multiply-adds, as in Lane). So on the CPU every checksum must be equal
  to the last bit, and `run.py` fails if one is not. The sum is the same
  64K strided partial sums everywhere.
- **The same data.** `common.h` and the Lane fill kernels make the same inputs
  from one hash.
- **The GPU runs both on one harness** (`gpu/harness.c`): the same buffers
  (device-local, host-visible), the same push constants (the GLSL kernels use
  buffer references, so their parameters are laid out as Lane's), the same
  subgroup size (32, full subgroups), alternating Lane and GLSL, timed with
  GPU timestamps around the dispatch alone.
  To compare builds of the compiler, give it more folders of Lane SPIR-V
  (`harness <lane> <glsl> [more...]`: all alternate in one process);
  `HARNESS_ONLY=<kernel>` runs one kernel, `HARNESS_STATS=<folder>` writes the
  driver's code and statistics.
- **The C AVX2 code of matmul, nbody, collatz, grayscale, particles and
  horner is the Lane kernel written with intrinsics**: the same loops, eight
  values at a time, so the gap is code quality alone. (sum and blur's AVX2
  code is laid out differently from their Lane kernels: sum walks rows where
  the kernel walks columns, blur loops over rows with no division or edge
  test inside: that part of their gap is the program, not the compiler.)
- **Idiomatic code in each language**, including Lane's rule that a varying
  `if` runs both sides (spec 6.2): the blur kernel guards its edge path with
  `if (any(...))`. Written the C way, without it, the Lane blur took 735 ms
  instead of 43.
- **Spread is shown**: median over 3 rounds of 10 runs (30 on the GPU), ± half
  the 10-90% spread. Memory-bound CPU kernels vary most from run to run.

## What it showed first (December 2026)

(Before the optimization pass below.)

On the GPU, Lane is at parity with GLSL on five kernels (5% faster to 13%
slower) and 2.2x slower on the ray tracer. On the CPU, Lane's code generation is well
behind C:

- **Memory-bound kernels** (saxpy, sum) run 6-18x slower than C on one
  thread; they should be at parity, limited by memory. Blur is 39x behind
  hand-written AVX2, gather 4x behind C.
- **Compute-bound kernels** are behind too: Mandelbrot is 2x faster than
  scalar C but 2.9x slower than hand-written AVX2, and the ray tracer is 2.3x
  slower than even scalar C.
- **Lane `fn` code** (no lanes) is 5-20x slower than scalar C.
- Two bugs the matrix found are fixed: `cpu.dispatch` ignored its pool (it
  used the last pool created), and a contiguous load whose unsigned index
  wrapped in an inactive lane crashed (`tests/run/contiguous_wrap.lane`).

## The first optimization pass

Profiling (`tools/profile.py`) found the time in overhead around the work,
not in the work. Fixed, each checked bit for bit against the interpreter:

- **A call per gang.** The runtime called a kernel once per gang of 8 lanes,
  and each call saved registers and reloaded every parameter. A kernel now
  runs all the gangs of its workgroup in one call: its parameters are loaded
  once, and between gangs only the ids change (for a 1-D group, + 8; the
  mask is left alone when the group is whole gangs).
- **Masked moves when every lane is on.** `vpmaskmovd` stores are slow on
  AMD Zen; a contiguous load or store with a full mask is now a plain move.
- **Bounds checks** of a contiguous index are one scalar compare (lane 0's
  index + 7 below the length), for 32- and 64-bit indices; `i < len(s)` with
  a u32 `i` compares in 32 bits.
- **Registers**: vector operations work on allocated registers directly
  (three-operand AVX) instead of copying through scratch registers, ymm6-7
  are allocated too (10 vector registers, not 8), constants are built in
  registers, values are no longer kept in stack slots for cold failure code,
  and unread components of `global_id` are not loaded.
- **Integer division**: unsigned 32-bit `/` and `%` run eight lanes at once
  through f64 (exact for every u32) instead of eight `div`s.

| kernel | Lane / best C before | after |
|---|---|---|
| saxpy | 6.5x | 2.6x |
| sum | 18.0x | 6.0x |
| mandelbrot | 2.9x | 1.8x |
| gather | 4.3x | 2.5x |
| blur | 38.8x | 15.3x |
| raytrace | 2.3x | 2.0x |

What remains is the code generator's shape: most values still pass through
stack slots, every address is computed per access, and uniform floats (all
of `fn` code's floats) live in memory. Closing the gap to C needs values in
registers by default and instruction selection over the IR, not more
patches. Two findings are not code generation:

- **sum** walks memory column by column: each item adds `xs[i + k*S]` over
  k, which the GPU coalesces across threads but one CPU thread reads with a
  256 KB stride. C written the same way (column by column) takes 14 ms, close
  to Lane's; the C in the table goes row by row.
- **blur's edge path** (nine clamped gathers) costs about 100 interior gangs
  and runs in 2 of every 256 gangs.

## The second backend

`compiler/native2.c` (spec/x86-backend.md) replaced the first backend:
instruction selection into a register-level IR, linear scan with spills
chosen by use density, cold code out of line. It compiles every function
here, the harness's `main` included; the first backend is gone.

| kernel | Lane / best C, first backend | second backend | Lane `fn`, first -> second |
|---|---|---|---|
| saxpy | 2.6x | 1.8x | 62 -> 20 ms |
| sum | 6.0x | 5.0x | 52 -> 23 ms |
| mandelbrot | 1.8x | 1.5x | 505 -> 116 ms (C scalar: 104) |
| gather | 2.5x | about 1.6x (C was noisy in the last run) | 115 -> 36 ms |
| blur | 15x | 16x | 93 -> 47 ms |
| raytrace | 2.0x | 1.3x | - |

See results.md for the numbers and spec/roadmap.md for what is next.

## Incremental builds

Run `build.bat release`, then `python bench/build_cache.py --runs 9`. To compare
with an older compiler, add `--baseline bin/lane-before-cache.exe` with a copy
of the old release compiler beside the same runtime object. The phase table in
`run.py` uses `--rebuild` to keep measuring full builds.

Median wall time on Windows, Ryzen 9 5900X, nine trials after one warmup,
including process startup and shutdown. Each trial runs the original compiler
over existing outputs, deletes the temporary project's `lane-out` for a cold
build, then repeats the build unchanged. The OS file cache stays warm.
The script checks the hit count and zero backend times on every warm build.

| Example | Original unchanged | Cold | Cached unchanged | Speedup vs original |
|---|---:|---:|---:|---:|
| stats | 319.7 ms | 340.9 ms | 39.3 ms | 8.13× |
| particles | 477.3 ms | 479.9 ms | 49.3 ms | 9.69× |
| raytracer | 466.5 ms | 488.0 ms | 54.3 ms | 8.59× |

### Module cache compared with output caching alone

Run `python bench/module_cache.py --baseline bin/lane-stage-one.exe --runs 11`
with a saved stage-one release compiler and the current release build.
Both compilers use the same runtime and standard library. Each gets its own
temporary copy of the project. The script primes the output caches, discards
one warmup pair per scenario, and alternates compiler order. These medians
come from the same run on the Ryzen 9 5900X. Wall times include process startup
and exit. Front-end times come from `LANE_TIME` and include cache lookup and
the shared lowering pass on a miss.

| Project and edit | Stage 1 wall | Stage 2 wall | Stage 1 front | Stage 2 front | Modules reused |
|---|---:|---:|---:|---:|---:|
| stats unchanged | 35.79 ms | 34.52 ms | 21.13 ms | 20.22 ms | 6/6 |
| particles unchanged | 42.32 ms | 41.29 ms | 28.86 ms | 26.62 ms | 8/8 |
| raytracer unchanged | 45.27 ms | 43.73 ms | 31.25 ms | 29.62 ms | 12/12 |
| modules unchanged | 63.59 ms | 59.57 ms | 48.74 ms | 45.01 ms | 16/16 |
| modules private edit | 341.64 ms | 340.81 ms | 79.33 ms | 75.82 ms | 15/16 |
| modules public edit | 343.85 ms | 343.77 ms | 78.02 ms | 80.75 ms | 3/16 |

The generated project has twelve clients importing a shared leaf. Each client
contains 100 additional private functions to exercise checking. The private edit
changes a helper's return value. The public edit adds or removes a public
function. All twelve clients recheck on the public edit, and their unchanged
signatures let the application reuse its check. Both edits still trigger a full
executable build and link, so overall edit times were essentially unchanged.
