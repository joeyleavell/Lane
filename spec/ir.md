# Lane IR

The compiler lowers checked code to one IR. Every backend starts from it: the
interpreter, SPIR-V (`spirv_gen.c`) and x86-64 AVX2 (`native2.c`). `lane ir <dir>` prints
it. The code is in `compiler/ir.c`, `compiler/lower.c` and `compiler/interp.c`.

## Shape

- A function is a list of basic blocks in **SSA form**. Each instruction defines
  at most one value.
- Each value is **uniform** (one value for the gang) or **varying** (one per
  lane). The printer writes `.v` after a varying instruction's name.
- A uniform operand of a varying instruction is broadcast implicitly, so the IR
  has no broadcast instruction.
- Values keep the memory layout of their type (scalar block layout). An
  aggregate is a value like any other: `extract`, `insert`, `make`.
- `lane_count` is an instruction (`lane_count`), not a constant. One IR serves
  every target, and the interpreter runs each test at several lane counts.

```
spmd fn escape(varying f32x2) -> varying u32 {
b1:   ; preds b0 b3
    %10 = phi.v u32 (b0: %8, b3: %41)          ; n
    %13 = phi.v bool (b0: %1, b3: %43)         ; the execution mask
    ...
    %19 = and.v bool %13, %18                  ; lanes still in the loop
    %20 = any bool %19
    branch %20, b2, b4
b2:
    ...
    %41 = select.v u32 %19, %40, %10           ; n += 1 only in active lanes
```

## Masks

- SPMD code keeps its execution mask in an SSA variable. The function's
  incoming mask is `entry_mask`.
- Memory, bounds-check and cross-lane instructions take the mask as an operand.
- Arithmetic does not take a mask. Inactive lanes compute values that are never
  observed. Every operation is defined, so they cannot trap.

| Source | IR |
|---|---|
| `if (c)` with uniform `c` | `branch` |
| `if (c)` with varying `c` | no branch: then-side under `mask & c`, else-side under `mask & !c`, then the masks merge |
| `while (c)` with varying `c` | the header branches on `any(mask & c)` |
| `return` / `break` / `continue` under varying control flow | the current lanes are removed from the mask; they rejoin after the loop (`break`), at the latch (`continue`), or never (`return`) |
| assigning a varying variable under a partial mask | `select(mask, new, old)` |
| `foreach` | a uniform loop that steps by `lane_count`; the index is `base + lane_id`, and the tail is masked |

## Memory

- Locals live in SSA variables, except arrays and locals whose address is taken
  or that are sliced. Those get an `alloca`.
- Addressing is explicit: `slice_ptr`, `slice_len`, `elem_addr`, `field_addr`.
  `load` and `store` record the access pattern from the type checker: scalar,
  contiguous (`a[i]` where `i` is `foreach` or `global_id.x` plus a uniform
  value), or gather.
- `bounds` traps on an out-of-range index in an active lane.
- Packed struct fields and bit ranges become `bits_get` / `bits_set` on the
  backing integer.

## Structured control flow

Lowering records the structure that SPIR-V needs, instead of the backend recovering it:

- A block that branches on a uniform condition is a selection header, with its merge block.
- A loop header names its merge (exit) and continue (latch) blocks, and holds only phis. The condition gets a block of its own, because a short-circuit `&&` may need blocks.
- A uniform `switch` lowers to nested selections.

The printer shows these as `; selection, merge bN` and `; loop, merge bN, continue bM`. The SPIR-V backend (`compiler/spirv.c`, `spirv_gen.c`) emits blocks in reverse postorder.

## A kernel's GPU copy

A kernel or a vertex or fragment stage is lowered twice, back to back: the masked IR above, which
the interpreter and x86 run, and a GPU copy (`IrFunc.simt`, not one of the module's functions) in
which varying conditions branch like uniform ones: `if`, `switch` and loops on a varying condition
are selections and loops, `break`, `continue` and `return` jump, and assignments take no `select`
(values merge in phis; the mask is the entry mask throughout). The GPU masks the invocations a
branch leaves out, so this is GLSL's shape: collatz's loop is its own work, not a mask, a select per
assignment and a subgroup `any` per iteration. `LANE_GPU_MASKED=1` uses the masked IR always (for
comparisons).

`compiler/simt.c` decides whether a kernel or stage, with the `spmd fn`s it calls, runs its copy.
The invocations a branch leaves out do not run, so what needs them keeps the masked IR:

- shuffles, reductions, `prefix_add` and `extract`, which read other lanes, and `foreach`;
- a barrier, or a derivative (`ddx`, `ddy`, `fwidth`, `sample`, `sample_cmp`), where some lanes may
  be off (`IrInst.partial`: under a varying condition, after some lanes returned, or in a loop lanes
  may have left);
- a uniform local assigned in a loop that lanes leave early (it has one value, with every
  iteration's assignments; a lane that left would miss some).

**Votes.** `if (none(alive)) { break; }` and `if (any(edge)) { if (edge) { ... } }` ask the gang only
to skip work. Lanes that branch skip their own, and the vote costs a subgroup operation and maximal
reconvergence, which keeps drivers from unrolling the loop. The copy branches on the lane's own
condition instead when a lane whose condition is false cannot tell the two apart: following the
blocks it can reach, both ways lead to the same place with equal values and no effect on the way
(for a loop: every later iteration changes nothing the lane still uses, and leaves by the same exit).
A vote whose answer shows (a step counter used after the loop, a store or another cross-lane
operation behind it) stays.

If any vote, or a `ballot`, `active_count`, `first_active` or `broadcast_first`, is left, all votes stay
as written and the module asks for `MaximallyReconvergesKHR`, so that the invocations counted are the
lanes that are on. That is for kernels, on devices that have it, in which no lane leaves a loop before
others: AMD's compiler (2026) gives loops with such an exit wrong values under maximal reconvergence,
or does not finish. The others run masked.

**In the SPIR-V** (`spirv_gen.c`): buffer elements are addressed as GLSL addresses them (a slice's
base as a pointer to a runtime array, then `OpAccessChain` with the index: `elem_ptr`); a phi of a
struct is a phi per member, since a driver may keep a struct whole and then not see what a loop
carries; an unsigned division is by `max(b, 1)`, and `x % b` is `x - q * b` with that quotient, which is
`x` for a `b` of 0; `min` and `max` test for NaN only where an operand can be one; an f32 minus is a
product with -1 where no denormal can show (AMD follows an `OpFNegate` with a flush).

## What explain reads

- Each instruction records its source node.
- Each instruction records whether it runs under a partial mask (`masked`).
- Each function keeps notes on statements whose cost depends on the data: a varying `if` or `switch`, a varying loop, a branch on `any()`, a varying `return`, `break` or `continue`, and `foreach`.

`lane explain` (`compiler/explain.c`) charges every instruction and note to its source line.

## Construction

SSA is built during lowering with Braun et al.'s algorithm ("Simple and
Efficient Construction of Static Single Assignment Form", CC 2013):

- Variables are read and written per block.
- Phis are created on demand, completed when their block is sealed, and removed
  at the end when they are trivial.
- Lowering runs right after a function body is type-checked, while the
  checker's per-node results still describe that body. A generic function is
  lowered once per instance.

## Interpreter

The interpreter also evaluates constants for the checker (`compiler/comptime.c`):

- The expression is lowered into a function of its own and run with a fuel limit.
- Any function it calls is checked and lowered on demand.
- A result that used SPMD code is computed at lane counts 4 and 16 and must agree.

For tests:

- `lane test <dirs>` runs every `test` block at lane counts 4, 8, 16 and 64.
  A test that depends on the lane count fails at one of them.
- `--lanes 8` picks one lane count.
- Slices point into real host memory. `std.mem` arenas and `cpu.dispatch` work.
- Kernels run one workgroup at a time, one gang after another.
- Not yet supported: textures, the GPU frame graph, and `group_barrier` when a
  workgroup holds more than one gang.

## The x86 backend

`compiler/native2.c` turns IR into x86-64 code (encoder: `compiler/x86.c`;
design and state: spec/x86-backend.md); `native_run.c` runs it under `lane
test --native`.

- Lane count 8 (AVX2). A value of aggregate type is split into leaves (one per
  scalar); a varying 4-byte leaf is one ymm register (8 lanes), a varying
  8-byte leaf two (lanes 0-3, 4-7), a uniform integer, bool or pointer one GPR
  and a uniform float the low lane of a ymm register. Bools are 0 or -1 in
  every lane. Values live in registers where linear scan finds room, else in
  spill slots.
- Contiguous loads and stores (a `.contiguous` access through
  `elem_addr(uniform base, linear index)`) are plain vector moves at lane 0's
  address when every lane is on, masked moves (`vpmaskmovd`/`vpmaskmovq`)
  otherwise: lowering marks an index linear only when every active lane's
  address is lane 0's plus `k` elements, and lanes that are off are not
  touched. Gathers of 4- and 8-byte elements are AVX2 gathers on 64-bit
  indices; stores through varying addresses and elements of several leaves go
  lane by lane, in lane order, so the highest lane's write wins, as in the
  interpreter.
- Every generated function has Windows x64 unwind data (`UNWIND_INFO`: the
  pushed rbp, the frame, the saved GPRs and xmm registers). The JIT registers
  it with `RtlAddFunctionTable`; executables carry it in `.xdata`/`.pdata`.
  So a fault in native code unwinds to the dispatch's handler (`lane test
  --native` reports "native code crashed") or reaches the runtime's report.
- A bounds check is its fast test in the hot path; only a failure runs the
  cold code that finds and reports the lane. A check the mask proves is
  dropped.
- Every SSE instruction is VEX-encoded (legacy SSE next to 256-bit code costs
  more than the work in small kernels), and calls into C are preceded by
  `vzeroupper`. Functions C calls (kernels, main) save xmm6-15.
  `LANE_NO_REGALLOC=1` spills every value; test.bat runs `lane test --native`
  both ways.
- Functions take `(args, ret, ctx, mask)` in the Windows x64 registers:
  argument block, result slot, the dispatch context (ids, shared memory,
  failure record) and the entry mask. A failure records its kind, function,
  node and lane in the context and returns; every caller checks after a call.
- f32 code runs with MXCSR FTZ and DAZ, like the interpreter. Helpers in C
  (`sinf`, `fmaf`, sampling, …) run under the default MXCSR and their results
  are flushed. An instruction that computes in f64 switches to the default
  MXCSR (from the context) and back: the interpreter never flushes f64.
  Conversions between f32 and f64 stay in FTZ/DAZ mode, which flushes the f32
  side as the interpreter does.
- Executables (`native_exe.c`): the same code generator with every absolute
  address (helpers, constant data, module variables, failure messages) as an
  ADDR64 relocation in a COFF object; `cpu.dispatch` calls the runtime's
  `lane_dispatch` with a descriptor (kernel, arguments in slot layout, grid,
  workgroup size, shared memory, barrier); extern "C" calls follow the Windows
  x64 convention. Frames of a page or more are probed page by page.
- Module variables and constants that are not numbers live in the
  interpreter's memory; a kernel reads their addresses from a table the
  dispatch fills, and `lane test --native` compares them like buffers.
