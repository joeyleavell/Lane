# The x86 backend, second generation

The first x86 backend (`compiler/native.c`, `native_gen.c`) gives every IR
value a frame slot and generates each IR instruction on its own, reading
operands from slots or, where linear scan found room, from registers. The
benchmark matrix (`bench/`) showed where that leaves Lane: on one thread 1.8x
to 15x behind C, with most hot instructions moving values between registers
and slots. This is the design that replaces it, function by function.

## Pipeline

```
IR function -> instruction selection -> MIR (virtual registers)
            -> liveness, linear scan, spill rewriting -> emission (x86.c)
```

`compiler/native2.c` is the new pipeline. `ng_function` tries it first; if a
function used an operation it did not cover, it would report that
(`LANE_NATIVE2_TRACE=1` names the IR instruction) and the function would go
through the first backend instead. Every function of the tests, examples and
bench compiles here now. Both follow the same
convention (below), so they call each other freely, and coverage grows one
operation at a time with `lane test --native` comparing every dispatch with
the interpreter bit for bit. `LANE_NATIVE2=0` turns the new pipeline off;
`lane build --debug` uses the first backend (its locals in the debug info are
not described by the new one yet).

## MIR

Close to x86: one MIR instruction is one machine instruction (or a small,
fixed expansion). Operands are virtual registers in two classes:

- `GP`: a uniform integer, bool (0 or -1), pointer or slice part; 64 bits.
- `Y`: a ymm register. A varying 4-byte leaf (eight lanes of i32, u32, f32 or
  a mask), half of a varying 8-byte leaf (two `Y` per leaf: lanes 0-3, 4-7),
  or a uniform float in the low lane.

Memory operands are `[base + index * scale + disp]` with virtual registers, so
address arithmetic folds into loads and stores. Blocks keep the IR's CFG;
critical edges are split before phi copies are placed.

Instruction selection is per IR instruction, with three exceptions that make
the code good:

- **Views cost nothing.** `extract`, `make`, `slice_ptr`, `slice_len`,
  `slice_make` and same-size `bitcast` map their result to existing virtual
  registers: no instruction.
- **Accesses fold their addresses.** A contiguous `load`/`store` whose address
  is `elem_addr(uniform base, linear index)` is one vector move at
  `[base + lane0(index) * size]`; a gather is `vpgatherqd` from the base with
  the indices widened to 64 bits (exact for every u32 index).
- **Kernels loop over their gangs** in the same call (as the first backend's
  gang loop): parameters and constants are selected once, before the loop.

## Registers

Linear scan over intervals from a liveness dataflow on MIR blocks. `GP` gets
rbx, rsi, rdi, rcx, rdx, r8, r9, r12-r15; `Y` gets ymm0-12. rax, r10, r11 and
ymm13-15 are kept for spill code and fixed expansions. An interval that
crosses a call keeps only callee-saved `GP` registers (rbx, rsi, rdi,
r12-r15) and is spilled if it is `Y`. When there is no free register, the
interval that ends last is spilled whole: its uses load into a reserved
register before the instruction, its definition stores after.

## Convention (shared with the first backend)

- `fn(args, ret, ctx, mask)` in rcx, rdx, r8, r9; the frame is
  `push rbp; mov rbp, rsp; sub rsp, frame`, with the four pointers stored at
  `F_ARGS`, `F_RET`, `F_CTX`, `F_MASK`, so failure exits, unwind data and line
  tables work the same.
- Arguments and results are in slot layout (`slot_size`): leaves in order, a
  varying leaf as its 8 lanes, a uniform one as itself; bools are 0 or -1.
- Callee-saved GPRs used are saved; functions called from C (kernels, `main`)
  also save the xmm6-15 they use. Lane-to-Lane calls preserve no ymm register.

## What makes the code good (so far)

- **Spill choice by use density.** When registers run out, the interval with
  the fewest uses per position held goes to the stack, each use counting 10x
  per loop around it (loops: a branch back to an earlier block in the
  layout). Spilling the interval that ends last instead spilled loop-carried
  values and made Mandelbrot slower than the first backend.
- **Hoisting.** Constants are selected into the entry block, and their
  broadcasts and those of a kernel's parameters are made once there.
- **Cold code out of line.** A bounds check is its fast test in the hot path
  and a branch to a cold block (laid out after every hot block) that finds and
  reports the failing lane. A check the mask proves (`if (i < len(s)) s[i]`)
  is dropped.
- **Fused tests.** `any`/`all`/`none` feeding a branch are one `vmovmskps`
  and a jump; `mask | false` and `mask & true` are the mask; a comparison
  with a constant flips the constant's sign bit, not the register's.

## Order of work

1. [x] Kernels and `fn` code without calls: parameters, ids, 32/64-bit
   integer and f32 arithmetic, comparisons, selects, conversions, views,
   bounds checks, contiguous, scalar and gathered loads and stores, branches,
   phis, `any`/`all`/`none`. (saxpy, sum, gather.)
2. [x] Calls between Lane functions; unsigned division; f32 math (min, max,
   clamp, abs, sqrt, floor, ceil, round, dot, length, normalize, cross), vector
   and uniform; f32 -> i32; swizzles, inserts; elements of several leaves
   (lane by lane); uniform loads under a varying mask. (Mandelbrot, blur, the
   ray tracer.)
3. [x] Everything else: f64 (each instruction carries the MXCSR mode its
   floating point needs; emission switches lazily and is back to
   flush-to-zero before anything leaves a block), narrow integers (re-normalized
   after arithmetic that can leave their width, on bitcasts and in qwords for
   33-63 bits), 8-byte elements and gathers (`vpgatherqq`), allocas (varying
   ones as a copy per lane and a vector of addresses), module variables, extern
   calls, `dispatch`, `gpu.spirv`, barriers (each gang a fiber; a barrier is a
   call that yields) and `group_shared` memory, textures, reductions and
   `prefix_add` in the interpreter's order, the other cross-lane operations
   (`vpermd` for shuffles), bit fields, `concat`, saturating arithmetic and
   conversions, signed division (vectors through f64, exact for 32-bit
   operands), matrix products, and run-time indexing of uniform aggregates.
   What AVX2 has no instruction for runs lane by lane inside one expansion:
   sin/cos/exp/log/pow/fma/fmod (the C helpers), bit counts, bit reverse, byte
   swap, rotates, 64-bit division, min, max and clamp, 64-bit integers to
   floats and floats to 64-bit integers. All 159 functions of the tests,
   examples and bench compile here (none fall back); the first backend remains
   only for `lane build --debug`.
4. Locals in the debug info; then the first backend is removed.
5. Move coalescing (phi copies), common subexpressions (`i / w` and `i % w`),
   loads folded into instructions, `f32x4` elements by shuffles instead of
   lane by lane, interval splitting.
