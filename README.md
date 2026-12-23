# Lane

Lane is a programming language for code that runs at full hardware speed with predictable cost, on CPU SIMD and on GPUs.

It is built around one execution model, SPMD (single program, multiple data). A CPU gang of SIMD lanes and a GPU subgroup are treated as the same thing, so the same kernel can run on either device.

> Status: design phase. The compiler is a C bootstrap skeleton; the spec is a draft.

## Tenets

1. **Predictable cost.** No hidden allocations, hidden control flow, or undefined behaviour that the optimizer exploits. A varying branch always costs both sides. Gathers and scatters are spelled out.
2. **Width-independent SIMD.** Code never names the SIMD width. `lane_count` is a per-target constant.
3. **Allocate up front.** No global allocator. Memory comes from arenas that are passed in explicitly.
4. **Bandwidth over branches.** Predication, bit packing and small types are first-class.
5. **Fast iteration.** No headers, no preprocessor, no template explosion. The compiler is the build system and keeps a resident daemon.
6. **Easy for AI to read and write.** One way to do each thing, a small spec, structured diagnostics, and a [skills file](spec/SKILL.md).

## Targets

| Target | Status |
|---|---|
| SPIR-V (Vulkan 1.3) | kernels run on the GPU (`lane test --gpu`) |
| Windows x86-64: AVX2 | executables and DLLs (`lane build`: development; `lane build --release`: release, through LLVM), and in process (`lane test --native [--release]`) |
| Windows x86-64: SSE4.2, AVX-512, AVX10 | planned |
| Other CPUs and OSes | later |

## Repository layout

```
compiler/   C11 bootstrap compiler, built as a single translation unit
runtime/    C runtime: gpu (Vulkan 1.3, bindless), dispatch thread pool, arenas
tools/      offline generators (vkgen: vk.xml -> bindings)
std/        standard library modules written in Lane
spec/       spec.md (language), SKILL.md (cheat sheet for AI and humans)
examples/   example programs
build.bat   builds the compiler
```

## Building

Requires `clang-cl` (LLVM) or MSVC `cl`. `build.bat` finds LLVM in its default install location even when it isn't on PATH.

```
build.bat            debug build -> bin\lane.exe
build.bat release    optimized build
```

### Development and release builds

Lane has two native backends, one for each job:

```
lane build              development build: Lane's own x86 backend, no optimization passes,
                        functions compiled on every core (LaneEngine's editor: ~0.5 s cold)
lane build --release    release build: LLVM, -O3, one module (LANE_LLVM_PARTS=auto: partitions
                        compiled at once and optimized together by ThinLTO, ~4x faster to build)
lane test --native --release   every dispatch compiled as release code, compared with the interpreter
```

Release code is faster than `--opt` on scalar code (LaneEngine's collision benchmark: 28% faster)
and about even on SPMD gang code (Lane's bench kernels: 0.94x `--opt`'s time overall, a few
kernels still 1.4x to 2.4x on one thread); spec/llvm-backend.md says where and why. Both write `lane-out/<name>/<name>.exe` (or `.dll`) with a PDB, and each output's build key
includes the backend, so switching rebuilds. `--opt` is the x86 backend with its optimization
passes (a secondary profile; `--backend llvm|x86` is the low-level switch). Release builds need
LLVM's `clang` as well as `lld-link`, from one LLVM installation: `LANE_LLVM`, `PATH`, the LLVM
installer's registry entry, `%ProgramFiles%\LLVM` (`winget install LLVM.LLVM`) or Visual Studio's
Clang tools, in that order. [spec/llvm-backend.md](spec/llvm-backend.md) describes the release
pipeline, what it checks and how it compares; [spec/x86-backend.md](spec/x86-backend.md) the
development one.

### Incremental project builds

`lane build --target editor` builds only the named manifest output.
`lane build --list-targets` prints the evaluated output kinds and names.
FastIDE uses `--startup` for Run and Debug, which selects the last executable
unless `--target NAME` specifies another one. F7 builds all outputs.
`--debug` keeps calls intact for breakpoints and stepping.

`bin\lane build examples\particles` reports each unchanged output as `(up to date)`.
Lane parses the project and evaluates the manifest on each invocation.
`lane-out/.lane-modules` records successful module checks and interface hashes.
An edit to a private function normally rechecks just its module. A public signature
change also rechecks direct importers and propagates through exposed types.
Generics, globals and compile-time execution use more conservative checks.
Set `LANE_CACHE_TRACE=1` to see which modules the manifest pass reuses.

When all outputs match, Lane skips the shared lowering pass, code generation
and linking. A miss still checks and lowers the output program for fresh IR,
then regenerates only the affected outputs.

When two or more outputs need building, each is built by its own `lane build --target`
process, as many at a time as there are processors (`LANE_BUILD_JOBS=N` caps them,
`LANE_BUILD_SERIAL=1` builds in one process). Their output is printed in the
manifest's order. LaneEngine's 12 executables rebuild about three times faster.

Each `lane-out/<name>/.lane-cache` stores SHA-256 digests of the compiler, relevant
build settings, module sources and transitive imports, and generated files. Native
outputs also track the CPU runtime object and linker path. Use `lane build --rebuild`
to refresh every output, including after replacing a linker or external library
in place. Deleting `lane-out` also clears the cache.

Run `python tests/build_cache.py` and `python tests/module_cache.py` for invalidation tests and
`python bench/build_cache.py` for median cold and unchanged build times.

### Libraries

`build.dll("game", "game")` in project.lane builds `lane-out/game/game.dll` from the module's
`@export pub fn` functions, with Lane's own calling convention and a PDB. A Lane program loads it
with `std.lib` and calls the exports as function values of the types it names:

```lane
let (l, ok) = lib.open("lane-out/game/game.dll");
var game = l;
let (add, found) = lib.symbol(fn (u32, u32) -> u32, &game, "add");
```

The library has its own runtime copy and module variables, shares the host's memory, and reports
failures with its own source lines. Two copies (two versions) load side by side. Calls work in
executables; `lane run` refuses them. Run `python tests/dll.py` and `python tests/data_relocs.py`.

### External modules

Beside project.lane, an optional project.imports maps one top-level module per
line, for example `eng=../LaneEngine/eng`. The right side is an absolute
directory or a path relative to this project. Spaces inside paths are preserved.
`import eng.scene` then loads the scene subdirectory of that directory. An
imported project resolves its own imports from its own project.lane. The std
prefix stays reserved. Native target folders include a .compiler identity for
hosts loading libraries built in a different project.

### The build coordinator

`lane serve [dir]` owns one project's builds, so editors, the engine's editor, agents and
scripts stop running `lane build` against each other. Ask it with `lane request [--json] [dir] CMD`,
which starts the server when none runs (from a copy in the temp folder, so the compiler can be
rebuilt meanwhile, and out of the caller's job):

- `lane request build`: a build, waited for and printed like `lane build`, with its exit code.
  `changed [files]` notes changes, `wait` waits for the latest result, `status` answers at
  once, `stop` ends the server. `--json` prints the reply: state, build ids, diagnostics.
- Changes are coalesced: a build starts once none has arrived for 150 ms. A change during a
  build makes it stale: its result is dropped and a newer build follows.
- A successful build becomes the working build: its outputs are copied to
  `lane-out/builds/<id>/` (named by `lane-out/builds/current.json`), so programs run from
  there never hold files the next build writes. A failed build keeps the working build.
  Each snapshot contains only emitted or verified binaries with their matching PDBs
  and current SPIR-V kernels with reflection. Coordinated builds re-emit shaders
  because shader cache records do not list individual entry points.
  An executable locked by an older session links directly into the new snapshot.
  The snapshot's `.compiler` holds the 32-byte build-cache compiler identity
  (path and contents). Native reload hosts can compare it before loading code.
- Each working build, and each native output, records the compiler that made it: `.compiler` (its identity) and `.compiler-path`. A request from a different lane.exe replaces the running server, so a build is always made by the compiler that asked for it (a host rebuilding a library for its own compiler).
- Diagnostics are data: `lane build --diagnostics FILE` appends each one as a JSON object per
  line (absolute path, line, column, code, message), which the server returns.

The protocol is one line in and one JSON object out on the pipe
`\\.\pipe\lane-build-<FNV-1a of the lower-case project folder>`. The server exits after an
hour without requests (`LANE_SERVE_IDLE` seconds). Run `python tests/coordinator.py`.

## Textures

Textures and samplers are 32-bit indices into bindless descriptor arrays, so a kernel or a stage takes
them as ordinary parameters. `load`/`store` use integer coordinates, `sample_lod` (and `sample` in fragment
stages) filters. Shadow maps use a compare sampler (`gpu.sampler(.linear, .clamp, .greater_equal)`, or
`SamplerDesc{ compare = true, compare_op = .greater_equal, .. }` in std.gpu) on a plain `tex2d<f32>`:
`sample_cmp_lod(depth, cmp, uv, ref, lod)` returns the filtered fraction of texels that pass `ref OP texel`
(hardware PCF), and `gather4_cmp` / `gather4` return the four texels of the bilinear footprint. They run in
the interpreter and native code too; see [the spec](spec/spec.md) ("Textures and samplers").

## Formatting

`lane fmt <files|dirs>` rewrites `.lane` files in the canonical layout (`compiler/fmt.c` describes it;
`--check` only lists the files it would change). The pre-commit hook in `.githooks` formats the staged
`.lane` files and stages the result; turn it on in a clone with:

```
git config core.hooksPath .githooks
```

## Documents

- [Language spec (draft)](spec/spec.md)
- [SKILL.md](spec/SKILL.md): a two-page cheat sheet to give an AI before it writes Lane
- [Roadmap](spec/roadmap.md)
