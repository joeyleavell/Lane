# The x86 backend

`compiler/native2.c` turns each IR function into x86-64 AVX2 code (lane
count 8); `native_gen.c` drives it per function and module (unwind data,
debug variables, the JIT) and `native.c` holds the shared state, the slot
layout and the C helpers native code calls. It replaced a first backend that
gave every IR value a frame slot and generated each IR instruction on its own,
reading operands from slots or registers: the benchmark matrix (`bench/`)
showed that left Lane 1.8x to 15x behind C on one thread, with most hot
instructions moving values between registers and slots. The first backend
was removed once every function of the tests, examples and bench compiled
here, bit-exact with the interpreter.

## Pipeline

```
IR function -> instruction selection -> MIR (virtual registers)
            -> liveness, linear scan, spill rewriting -> emission (x86.c)
```

A function using an operation this pipeline does not cover is an error that
names the IR instruction and its type. `lane test --native` compares every
dispatch with the interpreter bit for bit; `LANE_NO_REGALLOC=1` spills every
value (test.bat runs the native tests both ways, so the spill paths are
tested too).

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
- **Kernels loop over their gangs** in the same call: parameters and
  constants are selected once, before the loop. Kernels with barriers run
  each gang as a fiber instead; a barrier is a call that yields.

## Registers

Linear scan over live ranges with holes: from a liveness dataflow on MIR
blocks, each value's segments (positions in layout order), so a register is
reused in another value's holes; no interval splitting. Copies link values
that prefer one register (searched up to three copies away, copies in loops
first), so phi copies mostly vanish. `GP` gets rbx, rsi, rdi, r8, r9, r12-r15, rbp; `Y` gets ymm0-12 (shrinking to
ymm0-10 only in functions with instructions needing 4-5 vector spill slots).
r10, r11, rdx, rax and the remaining top ymm registers hold one instruction's
spilled values (enough for every kind; results share them with operands, except
in expansions), and expansions use rax, rcx and rdx as scratch. An interval that crosses a call keeps only callee-saved `GP`
registers and is spilled if it is `Y`. Temporaries (an expansion's own
registers) are never spilled and start at the instruction's uses, since they
are written before every operand is read.

## Convention

- `fn(args, ret, ctx, mask)` in rcx, rdx, r8, r9; the frame is
  `push rbp; mov rbp, rsp; sub rsp, frame`, with the four pointers stored at
  `F_ARGS`, `F_RET`, `F_CTX`, `F_MASK`, so failure exits, unwind data and line
  tables work the same.
- Arguments and results are in slot layout (`slot_size`): leaves in order, a
  varying leaf as its 8 lanes, a uniform one as itself; bools are 0 or -1.
  A uniform struct, tuple, array or union of more than 64 bytes is passed as
  the address of a copy nobody writes (8 bytes in the argument block), and
  returned in memory layout at `ret` ([Large aggregates](#large-aggregates)).
  Function values (`LaneFn`) and kernels' argument blocks do the same, and so
  does LLVM code called through a function value: a development host can load
  a release DLL.
- Callee-saved GPRs used are saved. Direct Lane-to-Lane calls preserve no ymm
  register. A function that other code may call (`ng_is_entry`: a kernel,
  `main`, an `@export`, a function used as a value: C callbacks, `cpu.spawn`, a
  release host calling a development DLL) also saves the xmm6-15 it uses, and
  all ten if it calls a Lane function: C and LLVM keep values in them over the
  call. The parallel build compiles again the few functions it had compiled
  before the front end met their use as a value (`npar_stale`).

## Large aggregates

A value is one virtual register per scalar leaf, except a uniform struct,
tuple, array or union of more than 64 bytes (`ng_big`, the LLVM backend's
threshold): that is held in memory, in Lane's memory layout (`native_mem.c`).
Split into leaves, a 600-byte struct filled in a local copied its 150 leaves
at every assignment, and one of more than 4096 leaves was refused (L0701).
Vectors, matrices, slices and varying aggregates are still split, so the
limit holds for a varying one.

`n2_mem_plan` decides before selection where each such value lives:

- **A slot**: storage of its own in the frame. Only the instruction that
  defines the value writes it.
- **Someone else's memory**: a parameter (the caller's), or what a load reads,
  when all its uses are in its block and nothing is written before the last.
- **Nowhere**: a value whose bits are all 0 (`undefined`, `T{ .. }`). Its uses
  write zeros.
- **A view**: a member or an element (at an index known to be in range: a
  constant, or one checked in the same block) is an address in the aggregate.
  A small struct read out of a large one is a view too, loaded where it is used.
- **In its only user**: a make or an insert that only another make, an insert
  or a store in its block takes is made there, in place.

Slots are shared by values never live at once (liveness over the IR, a bitset
per block). Two sharings remove copies: an insert takes the slot of the
aggregate it replaces, if that is not read again, and a phi that of its
sources. So `d.pads[p].axes[i] = x` on a local, four nested extracts and
inserts of whole aggregates in the IR, is one store. The slot of what is
returned is the caller's memory at `ret`. The remaining phi copies on an edge
are ordered so that none overwrites what another still reads, through a
temporary for a cycle (values swapped in a loop).

An insert does not work in place when making the new member reads the old
aggregate elsewhere (`v.a = S{ x = v.b, .. }`): it could read what it has just
written. Stores of memory a program can address allow the two to overlap.

Selection of the other instructions is unchanged: `n2_parts` of a value in
memory loads its leaves, `n2_y` the one leaf asked for, and a result made in
registers is stored to its slot. Two MIR operations do the rest: `M_COPY` and
`M_FILL` (zeros or a repeated 32-byte pattern), unrolled up to 256 bytes and a
loop above, using only rax, rcx and ymm14-15.

Measured on 2026-12-21 (Ryzen 9 5900X): a function that fills a 556-byte struct of
nested arrays in a local and returns it, per call.

| build   | before    | now    | the same through a pointer |
|---------|-----------|--------|----------------------------|
| `build` | 31,800 ns | 160 ns | 136 ns                     |
| `--opt` | 28,300 ns | 47 ns  | 43 ns                      |

LaneEngine's editor.exe went from 19.8 to 10.4 MB, and
`lane build --rebuild --target editor` from 893 to 741 ms (medians of 10, taken in
turns on a busy machine). In exchange, `--opt` no longer computes a small
struct-returning function away once it is inlined: 0 -> 5 ns a call.

## What makes the code good (so far)

- **Lane 0's index.** A contiguous access needs only lane 0's index (lane k's
  is it + k): `global_id.x`, `lane_id` and their sums and conversions with
  uniform values are also computed as scalars, and the index vectors are
  usually never made; wrap-around and bounds reports rebuild lane k's index.
- **Inlining.** Small functions called from the same unit (up to 400 IR
  instructions, not in a recursion) are inlined into a private copy of the
  caller (`native_inline.c`): no argument block, frame, or ymm spills around a
  call. The interpreter and SPIR-V keep the calls. A failure in inlined code
  names the caller. `LANE_NO_INLINE=1` turns it off.
- **Value numbering.** Repeated pure instructions are dropped, over the
  dominator tree (a block reuses what dominating blocks computed: constants,
  broadcasts, `i / w` and `i % w`'s shared division, a loop condition's
  `x * x` in its body); vector constants are made once in the entry block.
- **Critical paths.** Chains of and/or/xor are rebuilt so the operand ready
  last (by estimated latency in its block) is combined last: Mandelbrot's
  `mask & (n < 256 & |z|^2 < 4)` becomes `(mask & n < 256) & |z|^2 < 4`.
  `bench/tools/loopshape.c` times C versions of the loop that differ in one
  thing each; this order was most of the gap to clang.
- **Loop rotation.** A loop's back edge jumping to a small header gets a copy
  of the header: one branch an iteration.
- **Division of linear indices.** `i / w` and `i % w` with `i` linear and `w`
  a uniform u32: lane 0's quotient by one 64-bit multiply (M = 2^64 / w
  rounded up, made once per workgroup; exact for 32-bit operands, after
  Lemire, Kaser and Kurz), the other lanes from it by a compare. A divisor
  below 8 or of 2^31 and up, or indices wrapping past 2^32, go lane by lane.
- **Division stepped from gang to gang.** `global_id.x / w` and `% w` in a
  kernel with 1-D workgroups, run once in every gang: lane 0's quotient and
  remainder are made by one `div` in the entry block and stepped per gang
  (r += 8; at w, r -= w and q += 1: no multiply), the lanes from them as
  before. Mandelbrot 2% faster; blur unchanged (its q and r are spilled:
  a reload and a store a gang for the multiply).
- **`f32x4` elements.** Contiguous 16-byte elements of four 4-byte leaves move
  as four 32-byte loads or stores and a transpose (`vperm2f128`,
  `vunpcklps`/`vunpckhps`, `vshufps`) when every lane is on.
- **One check for a contiguous load.** A load from a slice by a linear index
  takes its fast path when lane 0 + 7 is below min(length, the index type's
  range): every lane in bounds and none wrapped, so the load is unmasked
  (inactive lanes read real data nobody observes). Right after its bounds
  check the two are one compare, and the exact check returns to the load's
  general path (mask, wrap, partial gangs), out of line. `i / w` and `i % w`
  come from one instruction.
- **One guard for loads at constant offsets.** Contiguous loads from one
  slice at small constant offsets from one linear index (blur's `src[a - 1]`,
  `src[a]`, `src[a + 1]`) share a guard made at the first: a + min >= 0 and
  a + max + 7 below the bound. Where it holds each is `test`, `je`, an
  unmasked `vmovdqu` at base + a * 4 + offset * 4: no index to make, no
  compare. Else each takes, in cold blocks, its own index, check and load.
- **Slow paths out of line.** The lane-by-lane, partial-gang and wrapping
  paths of contiguous accesses, divisions and transposes are moved after the
  function's code (`x_cold_begin`/`x_cold_end`, `x_relayout`); the fast path
  runs straight through with no taken jump. Line records follow the code.
- **Workgroups chained in one call.** A kernel with one-dimensional
  workgroups of whole gangs, in a one-dimensional grid, without barriers or
  shared memory, goes on from its last gang to the next workgroup's first
  (`group_id.x` + 1, local ids back to the start, `subgroup` 0) up to
  `ctx->group_end`: the runtime (and `lane test --native`) runs a chunk of
  workgroups in one call, so the ids' divisions, `gang_setup`, and the
  kernel's entry and exit are paid per chunk, not per workgroup. A failure
  is recorded for the workgroup the call stopped in.
- **Scalar loops as clang compiles them.** A compare feeding a branch is
  `cmp; jcc`; `a && b` chains are threaded to branches (no bools made);
  constants are immediates and float constants fold; loop-invariant code
  leaves every natural loop (cheap ops even from paths some iterations
  skip); bounds checks implied by a dominating `i < len` are dropped, and a
  loop whose checks are on `i + a` (`i < n` its test) gets a copy without
  them, run when `n + a <= len` holds, tested once before it; loads fold
  into the arithmetic reading them (`vaddss xmm, xmm, [m]`); straight-line
  blocks merge; loop tops are 64-byte aligned (Zen 3).
- **Group guards as one compare, hot copies after them.** Loads at constant
  offsets from one index (`src[i - 1]`, `src[i]`, `src[i + 1]`) share
  `t < max(len, span) - span` (`lea; cmp; jae`, the limit outside the
  loop); after it the code between the loads runs in copies where it holds
  (no further tests, the loads folded), and the cold path keeps the checks.
- **The gang latch updates only the ids something reads**: lane 0 of
  `global_id.x` alone (`add dword [ctx], 8`) in a kernel with no calls that
  makes its id vector from lane 0 in registers.
- **Gang-loop hoisting.** In kernels, what blocks every gang runs compute from
  values made before the gang loop is made once per workgroup.
- **Spills cost little.** A vector instruction reads a spilled source from
  its slot; a result stored to its slot is not reloaded by the next
  instruction; GP immediates and zero/all-ones vectors are made again at
  their uses instead of spilled.
- **One gather.** `vpgatherdd` when every active lane's index is below 2^31
  (always for i32 indices), else two `vpgatherqd` on 64-bit indices.

- **Spill choice by use density.** When registers run out, the interval with
  the fewest uses per position it is live (over its segments, not from its
  first position to its last) goes to the stack, each use counting 10x per
  natural loop around it (a branch to a block that dominates it). Spilling
  the interval that ends last instead spilled loop-carried values and made
  Mandelbrot 2x slower. Counting a branch back in the layout as a loop made
  every cold block (laid out last, returning to the middle) a loop level
  around the code between: blur's running sum, also live in such a block,
  spanned the function and was spilled first. Splitting live ranges at loop
  entries and around inner loops was tried: blur gained nothing, the ray
  tracer lost 30% (copies in loops), so it is not done.
- **Hoisting.** Constants are selected into the entry block, and their
  broadcasts and those of a kernel's parameters are made once there.
- **Cold code out of line.** A bounds check is its fast test in the hot path
  and a branch to a cold block (laid out after every hot block) that finds and
  reports the failing lane. A check the mask proves (`if (i < len(s)) s[i]`)
  is dropped.
- **Fused tests.** `any`/`all`/`none` feeding a branch are one `vmovmskps`
  and a jump; `mask | false` and `mask & true` are the mask; a comparison
  with a constant flips the constant's sign bit, not the register's.
- **Uniform loops keep their mask.** Lowering runs a uniform loop that no
  lane leaves early (no `break`, `continue` or `return` in it) under the mask
  it was entered with, as that one value: no mask phi per iteration, so what
  is declared in a varying `if` and updated in the loop needs no blend, and
  the loop's masked accesses see the `if`'s mask. Loop versioning then takes
  the loop's uniform bounds checks (masked or not) and its tests of whether a
  lane of that mask is on: the copy runs when the lengths hold and a lane is
  on, with neither (nbody 2.2 -> 1.44 ms, C 1.41; matmul 28 -> 22 ms, faster
  than C's 27; the ray tracer 32 -> 27 ms).
- **If-conversion.** A uniform `if` whose two ways are a few pure
  instructions (no load, store, division or call), each entered only from
  the test and both going on to one block, is both ways and a `cmov` per
  value they set, with the condition's compare made again at each `cmov`. A
  `cmov` needs no scratch register: the flags first, then the result, which
  may share a register with any operand.
- **32-bit forms.** An add, sub, logic operation, multiply, left shift or lea
  whose result is only zero-extended from 32 bits is done in its 32-bit form
  (which zero-extends): u32 arithmetic has no `mov r32, r32` after each
  operation. Multiplications by 3, 5 and 9 are `lea [a + a*2/4/8]`, with a
  constant added folded in (`3n + 1`: one lea). Collatz's `fn` 19.3 -> 10.3
  ms, C 9.97.
- **Vector details.** Shifts by a constant are immediates; u32 -> f32 of a
  value below 2^31 (`x & 0xFF`, `x >> 8`) is one `vcvtdq2ps`; a 4-byte load
  only a broadcast reads is folded into it (`vpbroadcastd ymm, [m]`); arrays
  of structs of 2 to 8 consecutive 4-byte fields (`f32x3`, a 24-byte
  particle) move four lanes at a time through 4x4 transposes. Memory keeps
  the layout the program declared: these change which instructions read it,
  never where the bytes are. A program that wants a struct of arrays writes
  one.

- **Fused multiply-adds.** `a * b + c` is one `vfmadd` (FMA3: `231` when the
  result shares the addend's register, `213` a factor's, else the addend copied
  in first), packed for a gang and scalar for a uniform; `fma()` and `dot`'s
  chain too (they were lane-by-lane C calls). The rule is the language's
  (spec 5.1), so the interpreter and SPIR-V compute the same bits.
- **Vector mask and blend peepholes.** Identity blends (`blend(m, x, x)`) are
  dropped; `a & ~x` is `vpandn`; `(m & c) | (~c & m)` is `m`; nested disjoint
  `if`/`else` blends bypass the `then` blend in pure lane-wise `else` chains
  and collapse to `blend(m, blend(c, x, y), base)`; single-bit `(x & 2^k) == 0`
  blend masks become `vpslld` into the sign bit; `blend(m, s + 1, s)` is
  `vpsubd(s, m)` for canonical 0/-1 masks; vector `vpmulld` by 0, 1, powers of
  two, 3, 5 and 9 becomes shifts and adds. Collatz 9.06 -> 4.99 ms (ISPC 5.48),
  ray tracer 28.1 -> 22.8 ms.
- **Coherent mask skipping, single-caller inlining and FMA variants.**
  Expensive masked vector regions (`vdivps`, `vsqrtps`, `vroundps`, gathers,
  math calls) whose results only feed blends under a mask `M` (or masks implied
  by `M`) are split behind `any(M)`, sinking store-free scalar loads and
  self-updating loop-latch phi copies into the `then` block so missed paths do
  zero moves; versioned loops under a single loop-invariant mask that is a
  no-op when all-zero skip straight to the loop exit. Single-caller functions
  up to 2000 IR instructions inline (promoting uniform arguments for varying
  parameters via broadcasts); `vfmsub`/`vfnmadd`/`vfnmsub` fold negated FMA
  operands and spilled memory operands; `n2_fold_loads` folds non-adjacent
  scalar loads into `vpbroadcastd ymm, [m]`; power-of-two `imul` becomes `shl`;
  and register-to-spill copies emit direct loads/stores. Ray tracer 22.8 ->
  11.2 ms (ISPC 11.1), scalar Mandelbrot 118 -> 102 ms, Horner 8.7 -> 8.0 ms.
- **Interior gang fast paths, linear wide compares and cold-block weights.**
  `M_VCMPWIDE` (`i < len(s)`) checks linear `lane0 + 7 < len` on the hot path
  so 1-D kernels never build the `global_id.x` vector; unsigned `u32` compares
  against zero use `vpcmpeqd(x, 0)` and non-constant unsigned orders use
  `vpmaxud` + `vpcmpeqd`, with De Morgan / double-not / blend-mask flipping in
  `n2_vpeep`; `n2_group_checks` hoists kernel guard limits to the entry block
  and clones the final load's single-use vector op so all loads in a group fold
  into `vaddps`; rare one-sided `any(...)` loops and cold/slow blocks are laid
  out after the hot loop and discounted in register-allocator spill weights;
  `M_LATCH` drops the unused mask pointer and skips unused vector id updates on
  workgroup boundaries; and `n2_gang_fast` specializes 1-D whole-gang kernels
  with stepped 2-D division (`M_LDIVS`/`M_STEPQR`) into a row-burst inner loop
  with strength-reduced row bases and combined slice guards when all lanes
  satisfy the interior predicates. Blur 4.34 -> 1.22 ms (0.28x; ISPC 2.35,
  hand-written C AVX2 1.14), Horner 7.23 -> 6.66 ms, gather 20.9 -> 19.6 ms,
  grayscale 6.84 -> 6.57 ms, matmul 22.4 -> 21.5 ms.
- **1-D gang burst paths and 256-bit AoS transpose.** `n2_gang_fast` extends
  to straight-line 1-D whole-gang kernels without 2-D division (`M_VCMPWIDE` on
  `lane0`), merging all slice bounds into one entry-block limit, rewriting
  contiguous loads/stores (`M_CLOAD`/`M_CSTORE`) into plain `M_VLOAD`/`M_VSTORE`
  and `M_AOS` (`pp == 2`) into unmasked stepping byte pointers (`pp == 3`),
  simplifying `vpand(all_ones, x)` -> `x`, and keeping non-linear gather checks
  (`M_BOUNDS_FAST` + cold `M_BOUNDS`) inline inside the burst loop. `n2_x_aos_tr`
  transposes both 4-lane half-gangs together in 256-bit YMM registers using
  `vinserti128`/`vextracti128` and full 32-byte `vmovdqu` stores/loads to
  `aos_area`, halving transpose work and eliminating store-to-load forwarding
  stalls. Saxpy 10.12 -> 8.69 ms (0.86x), particles 6.22 -> 5.25 ms (0.84x),
  horner 7.18 -> 6.55 ms (0.91x), gather 20.72 -> 18.88 ms (0.91x), grayscale
  7.11 -> 6.78 ms (0.95x).
- **Varying-loop counter scalarization and dead loop-mask blend elimination.**
  In 2-block varying `while` loops (`H -> B -> H`) with a monotonically
  shrinking canonical loop mask `M_phi` (`M_next = M_phi & ...` or `~c & M_phi`):
  a constant-initialized counter guarded by `n < C` and updated strictly via
  `vpsubd(n, M_next)` is lifted to a scalar countdown at `B`'s latch (`subq $1;
  jne`, with `M_ALUI` fusing its flags directly into an adjacent `M_BR`),
  removing the vector compare from the loop header; and loop-carried vector
  phis dead outside `(H, B)` whose uses in `(H, B)` are pure lane-wise ops
  sanitized by `M_phi` or a submask before reaching any live-out value or
  branch drop their `vblendvps(M_next, new, old)` update, breaking the critical
  loop recurrence off the mask path. (`vptest` for `M_BRMASK` was tried and
  dropped: on Zen 3/4 `vmovmskps + test; jcc` is 5% faster in Collatz.)
  Mandelbrot 19.27 -> 14.46 ms (0.75x; faster than hand-written C AVX2 15.5 ms
  and ISPC 18.1 ms), Collatz 4.90 -> 4.41 ms (0.90x; ISPC 5.48 ms, C 10.6 ms).
- **Compact x86 encoding, u32/linear loop versioning and FMA load folding.**
  `x_modrm_mem` emits `disp0`/`disp8`/`disp32`, `x_alu_imm` and
  `x_cmp_mem32_imm` use `imm8` (`0x83`) when in range, and `x_vex` emits 2-byte
  `C5` VEX prefixes when eligible. `n2_version_loops` unwraps 32-bit
  normalizations (`M_NORM`), matches power-of-two shifted induction indices
  (`(i << S) + a` / `i * 2^S + a`), and versions linear lane-0 `M_BOUNDS_FAST`
  (`w == 3`) plus their following `M_CLOAD` (`pp == 1`) into plain `M_VLOAD`s
  behind a single preheader range check. `n2_fold_loads` folds single-use
  vector and scalar loads directly into `M_FMA` (`231`/`132`/`213` memory
  forms) and peeks through single-use `M_VMOV`s. Matmul 19.34 -> 17.84 ms
  (0.92x; faster than AVX2 C 19.7 ms; MT 1.93 -> 1.61 ms), scalar sum 8.06 ->
  6.48 ms (0.80x), scalar gather 16.87 -> 15.96 ms (0.95x), particles 5.12 ->
  4.95 ms (0.97x).
- **Dynamic 13-YMM pool, multi-clause rare-path sinking and hot-only density.**
  `n2_allocate` sizes the vector register pool per function (`ymm0-12` when all
  instructions need at most 3 vector spill slots, reserving 4-5 slots only when
  needed), with `n2_x_tr4_256` rewritten to 3 scratch YMMs (`ymm13-15`) and
  `M_LDIVS` handling `oq == dB` without early-clobbering. `n2_mark_rare` also
  recognizes multi-clause short-circuit fallback regions (`>= 3` `M_BR`
  predecessors whose dominator subtree holds an inner loop, such as scalar
  blur's clamping fallback), marking them `slow` and sinking them after hot
  blocks; `n2_density` measures live length over non-cold, non-slow blocks so
  cold/rare spans do not penalize hot loop variables. `n2_vpeep` also folds
  `M_U2F` to a single `vcvtdq2ps` when bit 31 is proven clear. (2x sequential
  burst unrolling in `n2_gang_fast` was tried and dropped: 0.99-1.02x in 9-round
  A/B.) Ray tracer 11.46 -> 10.83 ms (0.94x; faster than ISPC 11.1 ms), scalar
  blur 14.06 -> 9.48 ms (0.67x), scalar nbody 10.63 -> 9.96 ms (0.94x), scalar
  horner 22.51 -> 21.70 ms (0.96x).

## Compile time

Compile speed is one of Lane's tenets, measured with run time in the
benchmark matrix (`bench/results.md`, Compile time): an optimized `lane.exe`
builds the bench and a corpus of 20 renamed copies of it, phase by phase
(`LANE_TIME=1 lane build` prints `T lines .. front .. codegen .. object ..
link .. spirv .. total ..`), next to clang-cl -O2/-O0 on the same C and
glslangValidator on the same GLSL. First numbers: the corpus (12k lines, an
executable and 300 SPIR-V kernels) in about 530 ms, 23k lines/s; clang -O2
the same C at 1.1k lines/s. A pass is written to be linear or close to it
(liveness iterates in postorder, cleanup rounds are bounded); a profile of
the compiler (bench/tools/sample.c over `lane build`) found a liveness
fixpoint that was half the code generation, now a fifth. The largest piece
left is the link: lld-link, a process (about 95 ms to start) and its PDB.

On larger real-world programs (LaneEngine, 31k lines, 11 executables), four
superlinear bottlenecks surfaced once functions reached tens of thousands of
vregs: `n2_allocate` scanned every call position per vreg (`O(nv * ncalls)`),
kept dead-in-a-hole cold-block intervals in a flat per-register array
(`O(nv^2)`), and ran an `O(deg^2)` selection loop inside copy-coalescing BFS
on high-degree copy hubs; `n2_intervals` scanned bitsets bit by bit and
`memset` per block (`O(nb * nv)`); `n2_lvn` scanned the dominator value table
linearly (`O(N^2)`); and `n2_thread` nested three loops over blocks
(`O(nb^3)`). Replacing call checks with a prefix sum (`O(1)`), per-register
tracking with an active slot plus inactive min-heap keyed by next segment
start (computing eviction costs only when all registers are busy) and a
bounded pre-sorted copy BFS, word-level `ctz` bitset iteration with a stamped
sparse live list in `n2_intervals`, a scoped hash table in `n2_lvn`, inverted
block threading in `n2_thread`, and capping caller size in `native_inline.c`
(2000 IR insts for scalar `fn`, 4000 for kernels/`spmd fn`, with the 2000-inst
single-caller limit restricted to `spmd fn` callees) brought LaneEngine's full
serial rebuild from 47.7 s (45.0 s codegen at `adb076c`; `ui` 684 s at
`af2a29e`) down to 5.12 s (2.27 s codegen; `ui` 539 ms), while keeping all
SIMD runtime wins intact and speeding up scalar benchmarks 1.3x-2.9x.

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
   sin/cos/exp/log/pow/atan2/fma/fmod (the C helpers), bit counts, bit reverse, byte
   swap, rotates, 64-bit division, min, max and clamp, 64-bit integers to
   floats and floats to 64-bit integers. All 159 functions of the tests,
   examples and bench compile here.
4. [x] Locals in the debug info (each named local over its code, from the
   first backend's dataflow: in its registers for their intervals, in spill
   slots, or in pieces; `--debug` keeps every value a local takes in its own
   slot), and the first backend removed.
5. In progress. Done: live ranges with holes and copy coalescing, value
   numbering over the dominator tree, gang-loop hoisting, inlining, lane 0
   indices, folded spill loads, one gather, jump threading, reassociation,
   loop rotation, division of linear indices by a multiply, `f32x4` elements
   by transposes, slow paths out of line, one check per contiguous load
   spill weights from natural loops and live segments (Mandelbrot 1.52x ->
   1.18x of AVX2 C, the ray tracer 1.33x -> 0.67x: faster than C; blur
   13.2 -> 6.3 ms). What is left in Mandelbrot: `n < 256` is a vector
   compare where C has a scalar counter. Blur (4x of a C that runs at memory
   speed; the memory-bound kernels swing 20-30% between runs on this
   machine, the compute-bound ones about 1%) checks each of its nine loads
   (one compare each; the indices differ by constants, so one check could
   cover three: now one guard), and its rarely run edge path's values,
   weighted as loops, take registers from the hot path. Per-workgroup cost
   (the kernel's entry and exit 26%, gang_setup 14%) is gone: workgroups
   are chained in one call. What is left is its own work: `i % w` (16%),
   `inside` (13%), `any()` (10%), the store (10%).
   Scalar code (`fn`): compare-and-branch, threading, immediates, constant
   folding, LICM everywhere, bounds facts, loop versioning, load folding,
   loop alignment, rbp allocatable, trip-count weights. Side by side with
   C (bench/tools/ab.py --vs-c, minimum times): scalar Mandelbrot 1.01x,
   gather 1.03-1.25x, saxpy 1.24x, sum 1.57x, blur 3.1x (C's blur is
   loop-unswitched and strength-reduced: 19 instructions a pixel); kernels:
   the ray tracer 0.70x, saxpy 1.2x, Mandelbrot 1.17x, gather 1.3x, blur
   4.3x, sum 5x (the kernel walks columns, 256 KB apart; C's AVX2 walks
   rows: a different loop order, not code quality).

## The development pipeline (lane build)

Lane's official pipeline: **development = this backend** (`lane build`), **release = LLVM**
(`lane build --release`, [llvm-backend.md](llvm-backend.md)). Both are checked against the
interpreter bit for bit by test.bat.

`lane build` compiles for development speed; `lane build --opt` (or `LANE_OPT=1`) runs the
optimization passes and inlining above, serially, as before (a secondary profile now that release
builds go through LLVM).

- **Front end.** A one-output build (`--target`, `--startup`, a parallel build's children) checks
  only project.lane's module and its imports for the manifest, then the output's own modules,
  once, lowering each function right after checking it. Before checking, the modules the roots
  reach are read, lexed and parsed on every core, following the imports (`prefetch.c`); the
  checker takes them in its own order and replays their diagnostics, so files and diagnostics
  are numbered as in a serial load (`LANE_NO_PREFETCH=1` turns it off).
- **Code generation.** No optimization passes and no inlining: selection, liveness, linear scan,
  emission. Functions compile on one worker per physical core (`native_par.c`). The workers start
  before the front end: a function is queued when the front end has lowered it *and* compiled code
  refers to it (the entry, `main`, as soon as it is lowered), so most of code generation overlaps
  checking. A serial merge appends functions in the order the one-thread backend reaches them;
  the object file is byte for byte the one-thread backend's (`LANE_SERIAL=1`, compared on the
  editor over repeated runs). `LANE_THREADS` sets the workers.
- **Debug info.** A plain build's PDB has each function, its frame and its lines (breakpoints,
  stepping, call stacks). `--debug` (FastIDE's F5) also describes the locals.
- **Linking.** lld-link, with the hybrid C runtime (static vcruntime, the Universal CRT from
  Windows, as lane.exe itself uses: the interpreter and executables run the same math).

### Measurements (2026-12-21, Ryzen 9 5900X, 12 cores / 24 threads)

LaneEngine's editor, 104,707 lines (`lane check editor`), from a clean export
(`git archive HEAD | tar -x`), `lane build --rebuild --target editor`, wall clock from process
start to the executable on disk (PowerShell `Measure-Command`), cold (no build cache):

| stage (ms)            | before (3e9a18a) | now  |
|-----------------------|------------------|------|
| front (check + lower) | 680              | ~240 |
| code generation       | 2,640            | ~20 after the front end (most runs during it) |
| object + PDB records  | 128              | ~25  |
| link (lld-link)       | 212              | ~125 |
| wall                  | ~4,000           | ~470 |
| lines/s               | ~26k             | ~223k |

`LANE_TIME=1` prints the stages, each backend pass (summed over threads) and peak memory;
`LANE_PROF=1` samples the compiler itself (`LANE_PROF_CALLERS=name`: who calls it);
`LANE_FN_TIME=1` each function's time. Incremental builds (unchanged outputs) are the build
cache's and are not counted here.

Run time of the code: LaneEngine's collision benchmark (tools/bench/collision) is 1.94x slower
on one thread and 1.79x on all threads than `--opt` (geometric mean over its 18 scenarios), with
identical answers.

The prefetch (read, lex and parse in parallel, ~50 -> ~19 ms) came after the table: measured
against `LANE_NO_PREFETCH=1`, interleaved under the same background load, it saves 60-80 ms
(564 vs 642 ms median on a busy machine).

What stands between this and 1M lines/s (0.1 s): checking (~100 ms) and lowering (~75 ms) run
on one thread; lld-link costs ~125 ms (~80 ms even for a tiny
program with the C runtime; a PE and PDB writer of our own, with the runtime prebuilt, would
remove most of it).
