---
name: lane
description: Writing, reading and fixing Lane code (.lane files): an SPMD language for CPU SIMD and Vulkan SPIR-V with uniform/varying types, exact-width integers, bit slicing and bindless GPU resources. Use whenever a task touches .lane files or the Lane compiler's output.
---

# Writing Lane

Lane runs one program across many **lanes** at once: SIMD lanes on a CPU, a subgroup on a GPU. Every value is **uniform** (one value for the whole gang) or **varying** (one per lane). The full spec is `spec/spec.md`; this page covers what you need 95% of the time.

## Syntax at a glance

```lane
import std.math;

const N: u32 = 1024;                       // compile-time constant

struct Particle { pos: f32x3, vel: f32x3 } // C layout, same on CPU and GPU

fn host_only(a: u32, b: u32) -> u32 {      // scalar: no lanes, no qualifiers
    var s: u32 = 0;
    for (i in a..b) { s += i; }            // half-open range
    return s;
}

spmd fn lerp(a: varying f32, b: varying f32, t: uniform f32) -> varying f32 {
    return a + (b - a) * t;                // params MUST say uniform/varying
}

kernel step(ps: []Particle, dt: f32) grid(1) group(64) {
    let i = global_id.x;                   // varying, contiguous
    if (i < len(ps)) {                     // varying if = predicated
        var p = ps[i];
        p.pos += p.vel * dt;
        ps[i] = p;
    }
}
```

- C-like: `;` ends statements, braces are required, and conditions go in `( )`.
- `let` is immutable and `var` is mutable. Types come after names (`x: u32`), and arrays and pointers are prefix (`[4]u32`, `[]f32`, `*const T`).
- Functions are free functions only: no methods, no overloading, no default arguments.
- **Precedence differs from C:** `& ^ |` bind tighter than comparisons, so `x & m == 0` is `(x & m) == 0`. Comparisons don't chain (`a < b < c` is an error).
- Assignment is a statement: no `a = b = c` and no `if (x = y)`.
- Struct literals are written `Point{ x = 1, y = 2 }`, with `=` and not `:`, and must name every field that has no default (`kind: Kind = KIND_A`, `up: f32x3 = f32x3(0.0, 1.0, 0.0)`, `name: []const u8 = "none"` in the struct). End with `..` to zero the rest: `Point{ x = 1, .. }`. Tuples are `(a, b)`, destructured with `let (a, b) = f();` (or `var (a, b) = f();` to change them).
- Where the type is already known, leave it out: `{ x = 1, .. }` for a struct and `.member` for an enum value. It works for arguments, fields, array elements, assignments, typed `let`/`var`/`const`, `return`, comparisons and `case` values:
  ```
  gpu.barrier(dev, cmd, [], [{ image = img, dst_access = { copy_write = 1, .. }, old_layout = .discard, new_layout = .copy_dst, .. }]);
  let b: Barrier = { image = 3, access = {}, .. };
  if (layout == .discard) { return .general; }
  ```
  `let x = .discard;` has no type to infer from (L0234): write `gpu.Layout.discard`. Module members are always qualified (`gpu.barrier`); there is no `use`/import-all.
- Tagged unions: `union Action { none, move: Move, delete: u64 }`; build with `Action{ move = m }`, `{ delete = id }` or `.none`; read only with `switch (a) { case .move(m): { ... } case .none, .delete: { } }` (`switch (&a)` makes `m` a `*Move` to change in place); `tag_of(a) == .move`. Exhaustive like enums.
- Reflection (`import std.meta;`): `comptime for (i in 0..meta.field_count(T)) { ... meta.field_name(T, i) ... meta.field(&v, i) ... }` unrolls over a struct's fields; `comptime if (meta.kind(meta.field_type(T, i)) == .float) { ... }` compiles only the side taken. Fields can carry metadata: `@range(0.0, 1.0) @hidden x: f32`, read with `meta.has_attr(T, i, "hidden")` and `meta.attr(T, i, "range", 0, f32)`. Enums: `meta.variant_count(E)` (no hand-kept `COUNT`), `meta.name_of(e)`, `meta.from_name(E, "name")`.
- Constants can call functions: `const TABLE: [256]u32 = make_table();` runs `make_table` at compile time. So can array lengths, `bits` bounds, comptime arguments and `static_assert`. They cannot use parameters, locals or module variables.
- Every local is initialized; `var buf: [64]u8 = undefined;` is the explicit opt-out. No shadowing: a name can be declared once per function.
- Untyped literals with no context default to `i32` / `f32`: `let n = 5;` is `i32`. Write `let n: u32 = 5;` when you mean `u32`.
- Character literals are integers: `'#'` is 35, so `if (text[i] == '#')` and `case ' ':` work on bytes. ASCII or an escape only (`'\n'`, `'\t'`, `'\''`, `'\x7F'`); text is UTF-8, so `'é'` is an error (L0006).

## Function kinds

| Kind | Runs | Rules |
|---|---|---|
| `fn` | once | all values uniform; can call `fn`; no `varying` |
| `spmd fn` | across a gang | **every param and the return must say `uniform` or `varying`**; locals are inferred |
| `kernel` | dispatched over a grid, one lane per grid point | params are uniform; `global_id`/`local_id` are `u32x3`; `grid(n)` needs `n` sizes in `group(...)` |

- To call a per-lane helper from a kernel, declare it `spmd fn`.
- `fn` code can call an `spmd fn` directly when all of its parameters are `uniform`; it runs on one gang.
- `foreach` loops are uniform control flow, so uniform counters can be updated inside one. They update **once per gang-iteration**: `count += 1` with a uniform `count` counts gangs, not elements. Declare `var count: varying u32 = 0;` and `reduce_add` it to count elements.
- `&&` and `||` on varying values evaluate both sides. On bool vectors (`p >= lo && p <= hi`) they and `!` go element by element, always evaluating both sides; both must be vectors (`boolx3(b) && v`).
- A `fn` called from SPMD code must get uniform arguments.
- No recursion in `spmd fn` or `kernel`.
- Kernels are never called directly. Pass the kernel itself: `cpu.dispatch(&pool, k, count, args…)` or `gpu.run(&frame, k, gpu.groups(n, 64), args…)`; the args are checked against `k`'s parameters.
- No `break` inside `foreach` (`continue` is fine).
- Storing a varying value to one uniform address (`out[0] = v`) is an error: reduce first.

## Types

- Integers: `u1`…`u64` and `i2`…`i64`, of any width. Also `bool`, `f16`, `bf16`, `f32`, `f64`.
- Small vectors: `f32x3`, `u8x4`. Matrices: `f32x4x4` (column-major). Swizzles: `.xyz`, `.rgb`.
- Uniform converts to varying implicitly. Varying to uniform must be explicit: `reduce_add`, `broadcast_first`, `extract`.

## Conversions: the most common source of errors

| Want | Write |
|---|---|
| widen (u8 → u32) | implicit |
| narrow, keeping the low bits | `trunc(u8, x)` |
| narrow with clamping | `sat(u8, x)` |
| int ↔ float | `f32(x)`, `i32(f)` (saturating) |
| reinterpret the bits | `bitcast(f32, u)` |
| enum or packed struct ↔ its backing integer | `bitcast(Op, x)`, `bitcast(u32, flags)` |
| typed literal | `u1(0)`, `u8(255)` |
| bool → int | `u32(u1(b))` |

Type arguments are ordinary arguments, so write `trunc(u8, x)`, never `trunc<u8>(x)`.

## Bits

```lane
let op:  u7  = w.bits[0..7];       // constant half-open range, LSB = 0, width 7
let f:   u5  = w.bits[off +: 5];   // runtime offset, constant width
let x:   u12 = concat(hi5, lo7);   // the first argument is the high bits
w.bits[7..12] = rd;                // rd must fit in u5 (u1..u5 widen implicitly)

packed struct Flags : u8 { alive: u1, kind: u3, team: u4 }  // widths must add up to 8; == and != compare every bit
enum Op : u3 { add, sub, mul }
```

- `popcount`, `clz`, `ctz` give a `u32` counted in the operand's width; `clz(0)` and `ctz(0)` are the width (32 for `u32`, 64 for `u64`) on every target, compile time included.
- Flags per element: `std.bits`, not `[]bool` and not hand-written `>> 6` / `& 63`. `var b = bits.create(&arena, cap);` (or `bits.view(words[..], cap)` over a `[N]u64`), `bits.get/set/clear/put/toggle(&b, i)`, word-wise `clear_all`, `set_all`, `copy_from`, `and_into`, `or_into`, `and_not_into`, `count`, `any`, `none`, `first_set(&b, from)`, `first_clear(&b, from)` (both give `cap` when there is none). Walk set bits: `var it = bits.iter_and(&alive, &visible); while (bits.next(&it)) { use(it.index); }` (`iter`, `iter_and`, `iter_and3`). `bool`/`[]bool` stay one byte per element, addressable and race-free; bits of one word are not.

## Branches and loops in SPMD code

| You want | Write |
|---|---|
| per-lane conditional work | `if (c) { … }`: predicated, both sides always cost |
| skip work when no lane needs it | `if (any(c)) { … }` |
| choose a value per lane | `select(c, a, b)` |
| fraction, angle (scalars and vectors) | `fract(x)` is `x - floor(x)`; `atan2(y, x)` as in C |
| a loop where lanes split the iterations | `foreach (i in 0..n) { … }` |
| a loop that every lane runs the same way | `for (i in 0..n) { … }` with a uniform `n` |

The idiom for this style of code: compute both sides with `select`, and wrap expensive optional work in `if (any(...))`.

## Memory access

- `a[i]` where `i` comes from `foreach` or `global_id` (or is that plus a uniform) is a contiguous load. Use it.
- `a[u]` with a uniform `u` is a scalar load.
- **Any other varying index is a compile error.** Write `gather(a, idx)` or `scatter(a, idx, v)`.
- Atomics in `kernel`/`spmd fn` code, every target: `let slot = atomic_add(&count[0], 1);` (each lane that is on adds, and gets its own old value), `atomic_add(&bins[v], 1)` (`&a[v]` with any varying `v` is fine here), `atomic_min/max/and/or/xor/exchange`, `let (old, swapped) = atomic_cas(&p[k], expected, desired);`, on u32/i32/u64/i64. Optional scope and order, together: `atomic_add(p, v, .device, .relaxed)` (`.subgroup/.group/.device`; `.relaxed/.acquire/.release/.acq_rel`, no `.seq_cst`). CPU targets run lanes in lane order; the GPU in its own order. In `fn` code use `cpu.atomic_*`.
- An array value (a struct's `[4]Lod`) can be indexed with a varying index: `mesh.lods[lod]`.
- There is no global allocator. Allocate up front from an arena: `mem.alloc(arena, T, n)`. Hot functions don't take an arena.
- `len(s)` gives a slice's length. `a[lo..hi]` and `a[..]` take slices (of a module `const` too: `TABLE[..]` is a `[]const T`), and `&x` takes an address.
- `p.*` is what a pointer points to: `count.* += 1;`, `let old = p.*;` (not C's `*p`). Fields need no `.*`: `p.field`.
- `defer stmt;` handles cleanup. There are no destructors and no exceptions.

## Cross-lane operations

`any` `all` `none` `ballot` `reduce_add/min/max/and/or` `prefix_add` `broadcast_first` `extract` `shuffle` `rotate` `active_count` `first_active`. They work on both CPU and GPU, and `lane_count` is a compile-time constant. **Never assume a particular `lane_count`.**

## GPU resources

```lane
resources Sim {
    particles: []Particle,          // rw buffer
    params:    *const SimParams,    // ro buffer
    albedo:    tex2d<f32x4>,
    smp:       sampler,
}
kernel update(res: Sim, dt: f32) grid(1) group(64) { … }
```

- Resources are bindless by default.
- Workgroup memory is `group_shared var tile: [256]f32;` together with `group_barrier();`.
- Raw SPIR-V: `extern spirv fn name(...) -> T = OpXxx [cap: …, ext: …];`

## GPU library (std.gpu)

Vulkan's model with Lane's types (spec §9.3). The device has what Lane needs; every pipeline shares one layout (bindless set 0 + 128 bytes of push constants), so there are no descriptor sets.

```lane
let (dev, e) = gpu.create_device(&arena, { .. });            // e != .ok: gpu.message(dev) says why
let (buf, _) = gpu.create_buffer(dev, { size = n * 4, usage = { storage = 1, copy_src = 1, .. }, .. });
let (k, _) = gpu.create_compute_pipeline(dev, { code = gpu.spirv(fill), info = gpu.kernel_info(fill), .. });
let (cmd, _) = gpu.create_command_buffer(dev);
let (timeline, _) = gpu.create_timeline(dev, 0);
gpu.begin(dev, cmd, .once);
gpu.bind_pipeline(dev, cmd, k);
var pc = gpu.push_constants(fill, gpu.range(buf, 0, n * 4), u32(3));     // a gpu.Buffer per slice/pointer parameter
gpu.push(dev, cmd, pc[..]);
gpu.dispatch(dev, cmd, (n + 63) / 64, 1, 1);
gpu.barrier(dev, cmd, [{ src_stages = { compute_shader = 1, .. }, src_access = { storage_write = 1, .. },
                         dst_stages = { copy = 1, .. }, dst_access = { copy_read = 1, .. } }], []);
gpu.end(dev, cmd);
let signal: [1]gpu.Signal = [{ semaphore = timeline, value = 1 }];
gpu.submit(dev, cmd, [], signal[..]);
gpu.wait(dev, timeline, 1, 1000000000);
```

- Creation returns `(handle, gpu.Error)`. Handles are checked: a destroyed one is refused.
- A `gpu.Buffer` is a range; `gpu.range(b, offset, size)` is part of one, usable anywhere a buffer is. `gpu.values(dev, b, T)` reads or writes `upload`/`readback` memory.
- Images: `bitcast(tex2d<f32x4>, gpu.texture(img))`; samplers: `bitcast(sampler, gpu.sampler_index(s))`. Layout changes go in `gpu.ImageBarrier`s (`gpu.Layout.discard`, `general`, `read`, `target`, `copy_src`, `copy_dst`, `present`).
- Descriptions end with `..`: names, attachments and clears left out are zero.

## Ray queries

Only where `gpu.properties(dev).ray_queries`; traces run on the GPU only (no `cpu.dispatch`). Spec §9.5, `std/gpu/ray.lane`, `tests/exe/gpu_rays`.

```lane
kernel shade(scene: accel, rays: []const gpu.Ray, out: []f32) grid(1) group(64) {   // scene: gpu.scene(dev, tlas), uniform
    let r = rays[global_id.x];
    let hit  = gpu.trace(scene, r);                         // closest: hit.hit, distance, instance, id, geometry, triangle, barycentrics, front
    let dark = gpu.occluded(scene, r);                      // any hit
    let q = gpu.ray_query(scene, r);                        // alpha test: q stays in this let
    while (gpu.proceed(q)) { if (solid(gpu.candidate(q))) { gpu.accept(q); } }
    out[global_id.x] = gpu.committed(q).distance;
}
```

- Host: `blas_sizes` -> `create_blas` (memory: usage `accel`) -> `build_blas` -> `barrier(accel_to_accel())` -> `build_tlas` from `gpu.InstanceRecord`s (`gpu.instance` on the CPU, `gpu.instance_spmd` in a kernel) -> `barrier(accel_to_shader(stages))` -> trace. `update_blas` refits, `compact_blas` shrinks.

## Graphics stages

```lane
struct Varyings { @position clip: f32x4, uv: f32x2, @flat material: u32 }   // integers must be @flat
struct Targets  { @target(0) color: f32x4, @depth depth: f32 }

pub vertex vs(verts: []const f32x3, view: f32x4x4) -> Varyings {
    let p = gather(verts, vertex_id);                                         // vertex_id, instance_id, draw_id
    return Varyings{ clip = view * f32x4(p, 1.0), uv = p.xy, material = instance_id };
}
pub fragment fs(verts: []const f32x3, view: f32x4x4, input: Varyings) -> Targets {   // same params, then the inputs
    if (input.uv.x < 0.0) { discard; }                                                  // frag_coord, front_facing, sample_id
    return Targets{ color = f32x4(input.uv, fwidth(input.uv.x), 1.0), depth = 0.5 };
}
// host: gpu.check_pipeline(vs, fs); gpu.spirv(vs); gpu.stage_info(vs).name; gpu.push_constants(vs, verts_buf, view)
```

- Not `in`: it is a keyword. Name the fragment input `input`.
- `ddx`, `ddy`, `fwidth` and `sample(tex, smp, uv)` (implicit level) work in fragment stages and the spmd fns they call.
- No `lane_count`, `lane_id`, `foreach` or lane-order cross-lane ops in stages (the gang size is not fixed); `any`/`all`/`none` are fine.

## C and Vulkan

```lane
type DWORD = u32;                                            // an alias: the same type
@link("kernel32") extern "C" fn lstrlenA(s: *const u8) -> i32;
let n = lstrlenA("text".ptr);                                // literals end in a NUL; s.ptr is a slice's pointer

import std.vk;                                               // Vulkan 1.3, C's names (tools/vkgen)
let info = vk.VkBufferCreateInfo{ size = 1024, usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .. };  // sType is filled in
var buffer: vk.VkBuffer = vk.VK_NULL_HANDLE;                 // handles are u64
let r = vk.vkCreateBuffer(device, &info, null, &buffer);     // null: any pointer type
```

- `@link("lib")` on every C function: executables link `lib.lib`, `lane run` loads `lib.dll`. Up to 20 arguments.
- `*void` / `*const void` take any pointer; `ptr_cast(T, p)` converts back. A writable `*void` needs a `var`'s address.
- From a kernel: `gpu.spirv(k)` (pCode), `gpu.kernel_info(k)` (`name`, `group`, `push_size`, `lanes` for `requiredSubgroupSize`), `gpu.push_constants(k, args...)` (bytes for `vkCmdPushConstants`). GPU memory goes in as `gpu.Buffer{ address, size }`; struct parameters must not hold slices or pointers, so pass GPU arrays as their own `[]T` parameters.
- Function values: `let f: fn(u32) -> u32 = double; f(3)`; fields and arrays of them; `null`. Callbacks C calls: `extern "C" fn wnd_proc(h: u64, msg: u32, w: u64, l: i64) -> i64 { ... }` passed where an `extern "C" fn(...)` is expected (integers, enums and pointers only). A C function pointer value (a COM vtable slot) is called like a function.
- Threads: `let t = cpu.spawn(&arena, f, args...); ... cpu.join(t);`. Atomics: `cpu.atomic_load(&x, .acquire)`, `atomic_store(&x, v, .release)`, `atomic_add`, `atomic_exchange`, `atomic_cas(&x, expected, desired, .acq_rel) -> (old, swapped)` on u32/i32/u64/i64.
- Full example: `examples/raytracer/vulkan.lane`.

## Textures

```lane
let img = gpu.texture2d(f32x4, w, h);                       // rwtex2d<f32x4>; converts to tex2d<f32x4>
let smp = gpu.sampler(.linear, .clamp);
store(img, p, v); let t = load(img, p);                     // integer coordinates; out of range: 0 / dropped
let c = sample_lod(img, smp, uv, 0.0);                      // float textures, normalized uv
let cmp = gpu.sampler(.linear, .clamp, .greater_equal);      // compare sampler (std.gpu: SamplerDesc.compare)
let lit = sample_cmp_lod(depth, cmp, uv, ref, 0.0);          // shadow PCF: f32 in 0..1 (sample_cmp in fragment stages)
let g = gather4_cmp(depth, cmp, uv, ref);                   // 4 comparisons; gather4(t, smp, uv, comp) for texels
```

Texels are `f32`/`u32`/`i32` with 1, 2 or 4 components. Compare builtins take an `f32` texture (a depth image on the GPU) and pass where `ref OP texel`; gather order is (x0,y1) (x1,y1) (x1,y0) (x0,y0). A texture is a `u32` index: `bitcast(tex2d<f32>, base + i)` picks one per lane. `cpu.dispatch` takes a `u32x2` count for a `grid(2)` kernel.

## Arithmetic rules worth remembering

- Integers wrap. `+| -| *|` saturate. Dividing by 0 gives 0. A shift of at least the width gives 0.
- Float `min`/`max` return the other operand when one is NaN. If several lanes `scatter` to the same element, which write wins is unspecified.
- Floats give the same bits on every target. `a * b + c` (and `c - a * b`, `acc += a * b`, ...) is always one fused multiply-add: written that way it is faster and more accurate. To round a product on its own, name it (`let p = a * b; p + c`). `dot` is a fused chain. Never fast-math implicitly: `fast { }` adds reassociation.
- Every operation is defined; nothing is undefined behaviour.

## Common errors and fixes

| Code | Message (short) | Fix |
|---|---|---|
| L0010 | expected `;` / `{` / `)` … | add the token; `if`/`for`/`while` bodies always need braces |
| L0011 | expected a declaration | statements go inside a function |
| L0020 | unknown name | check the spelling, or import the module and qualify the name (`mem.alloc`) |
| L0023 | name already declared in this function | pick a new name; there is no shadowing |
| L0027 | kernel cannot be called directly | dispatch it with `cpu.dispatch`, or record it with std.gpu |
| L0029 | not public | the declaration needs `pub` in its module |
| L0014 | comparisons cannot be chained | `a < b && b < c` |
| L0018 | expected a name, found a keyword | rename it (`kernel`, `type`, `test`, `fast` are reserved) |
| L0101 | parameter of `spmd fn` needs `uniform` or `varying` | add the qualifier |
| L0102 | varying value used where uniform is required | reduce it (`reduce_*`, `broadcast_first`) or make the target varying |
| L0103 | assigning to a uniform under varying control flow | make the variable varying, or test with `if (any(c))` |
| L0104 | `varying`, `foreach` or `lane_id` in a `fn` | make it an `spmd fn` |
| L0105 | `fn` calls an `spmd fn` with varying parameters, or that returns varying | dispatch a kernel, reduce inside the spmd fn, or make the caller SPMD |
| L0106 | `global_id`, `group_barrier`… outside a kernel | pass the value in as a parameter |
| L0200 | type mismatch | convert explicitly (§ Conversions) |
| L0201 | value of type uN does not fit in uM | `trunc(uM, x)` or `sat(uM, x)` |
| L0202 | `bits` range bounds must be compile-time constants | use `x.bits[off +: width]` |
| L0203 | packed struct widths add up to N, backing type is M | fix the widths or add a `_: uK` padding field |
| L0204 | mixed operand types | convert one side explicitly; there are no implicit narrowing or sign changes |
| L0207 | missing return | return on every path, or end with `return` |
| L0208 | condition is not bool | compare: `if (x != 0)`; for a bool vector combine its elements (`v.x && v.y`) |
| L0213 | struct literal misses a field | name it, or end the literal with `..` (the rest are zero or their defaults) |
| L0215 | `bitcast` widths differ | bitcast between types of the same width; convert widths first |
| L0221 | switch misses an enum value | add the `case` or a `default`; a switch with a case for every value (all returning) ends the function, no `return` after it |
| L0234 | cannot infer the type of `{ ... }` / `.member` here | write the type: `T{ ... }`, `E.member`, or give the `let` a type |
| L0235 | enum has no such member | check the spelling (the message suggests the closest member) |
| L0236 / L0237 | f-string hole has no formatter / bad spec | holes take integers, floats, bool, `[]const u8`, enums; `.N` is for floats, `x` for integers |
| L0238 | f-string is not a value | pass it straight to `io.print`, `str.append`, `fmt.buf(out, ...)`, `fmt.write` (an `@fmt` parameter) |
| L0226 | `break` in `foreach` | use `continue`, or a `for` loop |
| L0240 | ray query misused | keep it in `let q = gpu.ray_query(scene, ray);`; pass `gpu.candidate(q)` or `gpu.committed(q)` to functions |
| L0301 | arbitrary varying index | `gather(a, i)` or `scatter(a, i, v)` |
| L0229 | compile-time evaluation failed | read the location inside the message: an `expect` or an index failed while computing the constant |
| L0230 | compile-time evaluation ran out of fuel | the loop probably never ends; check its condition |
| L0231 | stage interface | one `@position f32x4` in the vertex outputs; integers `@flat`; at most one `@clip_distance` (f32 or up to f32x4); fragment outputs `@target(n)` or `@depth` |
| L0232 | stage-only feature elsewhere | `vertex_id`/`frag_coord`/`discard`/`ddx` only in their stage; pass values to spmd fns |
| L0233 | not in a stage | no `lane_count`, `foreach`, reductions or shuffles in stages |
| L0302 | recursion in SPMD code | rewrite it as a loop with an explicit stack array |
| L0303 | write through `[]const` / `*const` | take a `[]T` / `*T` parameter instead |
| L0401 | call to an allocating function without an arena | pass an `*Arena`, or allocate in setup |
| L0702 | extern function has no implementation | add `@link("library")` (C functions come from a DLL) |

## Tools

- `lane check <dir>`: type-check a module (a directory of `.lane` files) and its imports. Run it after every edit.
- `lane fmt <files|dirs>`: the canonical formatter (4-space indent, lines of at most 100 columns, every block's `{` on its own line, but a block written on one line stays on one line while it fits). The repositories' pre-commit hook runs it on staged `.lane` files, so write code however is convenient and never hand-format or re-align. `--check` lists unformatted files; `--stdin` formats stdin to stdout. A file with syntax errors is left alone.
- `lane explain <dir> [fn]`: shows each source line's uniformity (`U`/`V`), IR op count, masking (`m`), memory patterns (contiguous, gather, scatter), and control-flow cost (predicated `if`, `any()` branch, loops that cost the slowest lane). Use it when asked about performance, and before claiming code is vectorized well. `--json` is the same data for tools.
- `lane test <dir>`: runs `test` blocks in the interpreter at lane counts 4, 8, 16 and 64. A test that passes at one lane count and fails at another has code that depends on `lane_count`.
- `lane eval <dir> <NAME>`: prints a constant's value. Use it to check a computed table or the project manifest.
- `lane build [dir]`: evaluates `project.lane`, checks the manifest and the output modules, writes SPIR-V for `build.spirv` outputs and an AVX2 executable for each `build.exe` output (`lane-out/<name>/<name>.exe`; needs `pub fn main() -> i32` and `build.avx2` in `cpu_targets`). Print with `std.io` (`io.print`, `io.print_int`, `io.print_uint`, `io.print_float`); time with `std.time` (`time.now_ns()`, a monotonic clock). Files: `let (bytes, err) = fs.read_file(&arena, path);` and `fs.write_file(path, bytes)` return `fs.Error` (`fs.describe(err)` for a message); `os.args(&arena)` is the command line after the program's name (`lane run dir -- a b` passes `a b`), `os.env(&arena, name)` gives `(value, found)`. Not at compile time.
- `lane run [dir]`: runs the module's `main` in the interpreter. The executable prints exactly the same.
- Formatting is f-strings, passed to an `@fmt` parameter: `io.print(f"{name}: {n} items, {ms:.2} ms\n");`, `str.append(&b, f"{id:08X}")`, `let label = fmt.buf(tmp[..], f"fps {fps:.1}");` (`tmp` a `[64]u8`: the text, cut to fit). Holes take integers, floats, bool, `[]const u8` and enums (their names); the spec is `[[fill]<|>|^][0][width][.precision][x|X]`. An f-string is not a value (`let s = f"..."` is L0238); nothing is allocated.
- Text is `[]const u8` (UTF-8). `std.str`: `var b = str.builder(&arena, 64); str.append(&b, "x = "); str.append_float(&b, x); io.print(str.text(&b));` (also `append_int`, `append_uint`, `append_fixed(&b, v, decimals)`, `append_byte`); `str.parse_float(s)` / `parse_int` / `parse_uint` return `(value, ok)` and reject anything but the whole number; `str.lines`, `str.words`, `str.split(&arena, s, ',')` and `str.trim` return views, not copies; `str.equal`, `str.find`, `str.starts_with`.
- Type arguments can be any type: `mem.alloc(&arena, []const u8, n)`, `mem.alloc(&arena, [4]f32, n)`. `size_of(T)`, `align_of(T)` and `offset_of(T, field)` are compile-time `u64`s.
- `lane build` is the development build (fast to build); `lane build --release` builds the same outputs optimized by LLVM (needs LLVM's clang; faster than `--opt` on scalar code, about even on SPMD kernels). `lane test --native --release` checks the release code against the interpreter.
- Executables come with a PDB: debug them in Visual Studio, WinDbg or lldb (breakpoints on Lane lines, call stacks, locals; varying locals show their 8 lanes). Build with `lane build --debug` to keep every local visible (lldb cannot read values in vector registers otherwise). A crash prints a Lane backtrace.
- `lane spirv <dir> [--lanes 32]`: one SPIR-V module plus reflection JSON per kernel. On the GPU a kernel's first `group(...)` size must be a multiple of the lane count, so write `group(64, 1)`, not `group(8, 8)` (L0602). Not supported there yet: cube textures, local arrays, module variables (L0601).
- `lane test --native <dir>`: also runs every `cpu.dispatch` as native AVX2 code (lane count 8); results must match the interpreter bit for bit. Not supported natively yet: extern functions and `cpu.dispatch` inside a kernel (L0701).
- `lane test --gpu <dir>`: also runs every `cpu.dispatch` on the GPU and checks the results match the interpreter (exactly, or within 1e-3 for kernels using float division, `sqrt` or transcendental functions). A kernel that uses an atomic's old value, or exchanges or compare-and-swaps, is compared as multisets (the same elements in any order), since the GPU picks the lanes' order. GPU buffers must come from an arena (`mem.alloc`).
- `lane ir <dir>`: prints the IR. Varying values are marked `.v`, and loads and stores show `.contiguous` or `.gather`.
- `lane bench` (planned).
- `--json` on any command gives machine-readable diagnostics.
