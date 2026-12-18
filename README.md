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
| Windows x86-64: AVX2 | executables (`lane build`), and in process (`lane test --native`) |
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
