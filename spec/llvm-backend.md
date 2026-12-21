# The release backend (LLVM)

Lane has two native backends, and each has one job:

| build | command | backend | for |
|---|---|---|---|
| development | `lane build` | the custom x86 backend (`compiler/native2.c`, [x86-backend.md](x86-backend.md)), no optimization passes, functions compiled in parallel | the edit-build-run loop: LaneEngine's editor builds cold in about half a second |
| release | `lane build --release` | LLVM (`compiler/llvm.c`): Lane's IR as LLVM IR, optimized by LLVM at `-O3` and compiled by its x86 code generator | shipping: the fastest code |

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

## Compile time: partitions and ThinLTO

A program of more than a megabyte of LLVM IR is compiled in partitions: its functions, in the
order code generation reached them, split into pieces of about equal size (about one per MB, at
most two per core), each compiled by its own `clang -O3 -flto=thin` at once. `lld-link` then runs
ThinLTO: it imports and inlines across partitions and generates code on every core, and keeps
each partition's result in `lane-out/<name>/lto`, so a rebuild in which a few functions changed
regenerates only their partitions. A smaller program is one module, compiled by one clang,
without LTO. `LANE_LLVM_PARTS=N` sets the number of partitions (1: one module);
`LANE_LLVM_OPT=0|1|2|3|s` the optimization level (3 by default).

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

`--opt` (the x86 backend's ~25 optimization passes and inlining) stays, as a secondary profile,
not deleted. Reasons:

- It is the x86 backend's own quality check: test.bat runs `lane test --native --opt`, and the
  passes are what the development backend will draw on.
- It builds several times faster than `--release` (see the measurements), and with no `clang`.
- Measured run time is below; where `--release` is not faster than `--opt`, `--opt` stays useful
  until the gap is closed.

Retiring it (deleting the passes) is a separate decision to take once `--release` is at least as
fast everywhere that matters; nothing here deletes them.

## Measurements

See *Measurements* in the README of this change's commit and below (filled in by the session
that made LLVM the release backend).
