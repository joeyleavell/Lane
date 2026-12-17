# bench

The benchmark matrix: the same six kernels in Lane, C and GLSL, on the CPU
(x86-64, AVX2) and the GPU (Vulkan), with checks that every implementation
computed the same thing. The latest numbers are in [results.md](results.md).

```
python bench/run.py            # builds everything, runs 3 rounds, writes results.md
python bench/run.py --no-gpu   # CPU only
```

It needs `lane.exe` (build.bat), clang-cl (LLVM) and, for the GPU, the Vulkan
SDK (`VULKAN_SDK`) and a GPU with resizable BAR.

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
- **Idiomatic code in each language**, including Lane's rule that a varying
  `if` runs both sides (spec 6.2): the blur kernel guards its edge path with
  `if (any(...))`. Written the C way, without it, the Lane blur took 735 ms
  instead of 43.
- **Spread is shown**: median over 3 rounds of 10 runs (30 on the GPU), ± half
  the 10-90% spread. Memory-bound CPU kernels vary most from run to run.

## What it showed first (December 2026)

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

See results.md for the numbers and spec/roadmap.md for what is being done
about them.
