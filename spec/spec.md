# Lane Language Specification (draft 0)

This is a working draft. Sections marked **Open** are undecided. The aim is to keep the whole spec small enough to read in one sitting.

---

## 1. Design rules

These rules decide every question the spec does not answer directly.

1. **Cost is visible in the source.** Gathers, scatters, allocation, real branches and cross-lane traffic each have their own spelling. Nothing expensive happens implicitly.
2. **No undefined behaviour.** Every operation has a defined result on every target. The optimizer never reasons from "this can't happen".
3. **No hidden control flow.** No exceptions, destructors, implicit calls or lazy initialization.
4. **Inference is local; boundaries are explicit.** Locals may be inferred. Function signatures, struct fields and module exports are always written out.
5. **One way to do each thing.** No overloading, no implicit conversion chains, and a canonical formatter.
6. **Compile time stays linear.** No preprocessor and no textual inclusion. Each generic instantiation is built once per program.

---

## 2. Lexical structure

- Source files are UTF-8 and use the `.lane` extension. Identifiers are ASCII: `[A-Za-z_][A-Za-z0-9_]*`.
- Comments: `// line` and `/* block */` (blocks do not nest). `///` is a doc comment.
- Integer literals: `123`, `0x7F`, `0b1010`, `0o17`, with `_` allowed as a separator (`1_000_000`). A literal has no fixed type: it takes the type it is used as, and the compiler checks it fits. With nothing to take a type from (`let n = 5;`), an integer literal is `i32` and a float literal is `f32`. An integer literal can also become a float (`let x: f32 = 1;`).
- Float literals: `1.0`, `1e-3`, `0x1.8p3`. A float literal must contain `.`, `e` or `p`.
- Character literals: `'a'`, `'#'`, `'\n'`. A character literal is an integer literal whose value is the character's code (`'A'` is 65), so it compares with a byte of text: `if (s[i] == ',')`. It holds one ASCII character or an escape: `\n \t \r \0 \\ \' \"` or `\xNN` (any byte). Anything else is L0006: text is UTF-8, so a non-ASCII character is several bytes and has no single-byte literal; use a string.
- String literals: `"text"`, with the same escapes, are `[]const u8` (UTF-8). A NUL follows each one in memory without being counted by `len`, so `"text".ptr` is a C string.
- Statements end with `;`. Braces are required on every `if`, `else`, `for`, `while` and `switch` body.

**Keywords**

```
fn spmd kernel struct packed enum resources const let var
if else for while foreach in switch case default break continue return defer
uniform varying comptime import pub extern group_shared true false type null
```

The grammar is LL(1) and context-free. A declaration never needs name lookup to parse; C's `a * b;` ambiguity does not exist.

---

## 3. Types

### 3.1 Scalars

| Type | Meaning |
|---|---|
| `u1` … `u64` | unsigned integer of exactly N bits |
| `i2` … `i64` | two's-complement signed integer of exactly N bits |
| `bool` | true / false (stored as `u8` in memory, `u1` in a `packed struct`) |
| `f16`, `bf16`, `f32`, `f64` | IEEE-754 binary16, bfloat16, binary32, binary64 |

Integers whose width is not a power of two are value types. In memory they occupy the next power-of-two size (`u5` occupies one byte), except inside a `packed struct`, where they are bit-exact.

### 3.2 Vectors and matrices

- `f32x4`, `u8x16`, `i32x3` and so on: element type `x` count, with a count of 2–16. These are *small vectors*, one value holding several elements, as in shader languages. They are unrelated to SIMD lanes: a `varying f32x4` is `lane_count` separate 4-vectors.
- `f32x4x4`: a 4×4 matrix, column-major, with `m[c]` giving column `c`. Matrix sizes run from 2×2 to 4×4.
- Operators work element-wise on vectors. `*` between matrices, and between a matrix and a vector, is the linear-algebra product.
- Constructors: `f32x3(x, y, z)`, `f32x4(v3, w)`; a single scalar fills every component (`f32x3(0.0)`). A matrix takes its columns (`f32x2x2(c0, c1)`) or all its elements column by column; a single scalar gives that value on the diagonal (`f32x4x4(1.0)` is the identity).
- Swizzles: `.xyzw` and `.rgba`, for example `v.zyx` or `c.rgb`.

### 3.3 Aggregates and references

```
[N]T            fixed array; N is a compile-time constant
[]T             slice: pointer + u64 length, read-write
[]const T       read-only slice
*T              pointer, read-write
*const T        read-only pointer
fn(A, B) -> R   a Lane function as a value (fn code)
extern "C" fn(A) -> R   a C function pointer
struct S { … }  structure, C layout (natural alignment, fields in order)
```

- Pointer arithmetic is not allowed; index a slice instead.
- A slice can be made from a pointer and a length: `slice(p, n)`. It can also be taken from an array or another slice: `a[lo..hi]`, `a[lo..]`, `a[..]`.
- A slice of a constant array is a `[]const T` of its one copy in the program's data, so it stays valid for the whole run: `TABLE[..]`, `TABLE[4..8]`, `LEVELS[i].xs[..]`. Other constants can hold one (`const FIRST: []const u32 = TABLE[..4];`). A `const` declared inside a function lives like a `let`, as long as the function's call. An array that has no name (a call's result) must be given one first (L0214).
- `len(s)` gives the length of a slice or array as `u64`.
- `size_of(T)` and `align_of(T)` are a type's size and alignment in bytes, and `offset_of(T, field)` a struct field's byte offset (`offset_of(Header, bounds)`); all three are compile-time `u64` constants, usable in `const`s, array lengths and `static_assert`. A packed struct's fields are bits, so `offset_of` refuses one (L0200).
- A type can be an argument: `mem.alloc(a, []const u8, n)`. In an expression, `[]` followed by a type, `[N]` followed by a type name or `*`, and a leading `*` start a type; any other `[` starts an array literal.
- `&x` takes the address of a variable. `.` dereferences one level of pointer automatically: `p.field` works when `p` is `*S`.
- `p.*` is what `p` points to, to read or to write: `count.* += 1;`, `let old = p.*;`, `p.* = { a = 1, b = 2 };`. It works for a pointer to any type but `void` (L0200) and chains like any postfix operator (`pp.*.*`, `p.*[i]`, `p.*.bits[0]`); writing through a `*const T` is L0303. `&p.*` is `p`. A leading `*` always starts a pointer type, so C's `*p` is an error that says to write `p.*`.
- `*T` converts to `*const T` implicitly, and `[]T` converts to `[]const T` implicitly. Neither converts back.
- A function type `fn(A, B) -> R` (no `-> R`: nothing) holds a `fn` as a value, and `extern "C" fn(A) -> R` a C function pointer (§12). A function's name converts to a function type of the same signature where one is expected (`let f: fn(u32) -> u32 = double;`, an argument, a field); `null` is the null value of either; `==` and `!=` compare them. `f(x)` calls through one, from `fn` code only (L0104): SPMD code calls functions by name. A function value is 8 bytes. Lane's own values are its code in executables, and only mean something inside one program (and one `lane run`).
- For C: `*void` and `*const void` are C's `void *` and `const void *`. Any pointer converts to `*const void`, and a writable one to `*void`; `ptr_cast(T, p)` converts back. `null` is the null pointer of any pointer type (`let p: *u8 = null;`, `p == null`). `s.ptr` is a slice's pointer.

### 3.4 Uniformity

Every value in SPMD code is either **uniform** (one value shared by the whole gang) or **varying** (one value per lane).

```
uniform u32     // one value for the gang
varying f32     // lane_count values
```

- In `fn` (scalar) code there are no lanes, every value is uniform, and the qualifier is never written.
- In `spmd fn` and `kernel` code:
  - parameters and return types **must** state `uniform` or `varying`;
  - a local's uniformity is **inferred**: it is uniform only if every value it depends on is uniform and it is never assigned under varying control flow;
  - a local may state its uniformity, and the compiler reports an error if the inferred uniformity is different.
- A uniform value converts to varying automatically (broadcast). Varying to uniform must be explicit: `broadcast_first(v)`, `extract(v, lane)`, or a reduction such as `reduce_add(v)`.
- Storing a varying value to a uniform address (`out[0] = v`, or a field of a uniform pointer) is error L0102: every lane would write the same location.
- A local declared `uniform` and assigned under varying control flow is error L0103, because lanes may disagree about whether the assignment runs.
- A struct with any varying field is varying as a whole. A `varying Particle` is held in registers in SoA form.

`lane_count` is a compile-time `uniform u32` that is constant per target. Code must work for any power of two from 4 to 64.

---

## 4. Declarations

```
const MAX_LIGHTS: u32 = 256;        // compile-time constant
let x: f32 = 1.0;                   // immutable local
var acc: u32 = 0;                   // mutable local
let y = x * 2.0;                    // type inferred from the initializer
```

- Locals must be initialized. `var buf: [64]u8 = undefined;` is allowed, but it is the only way to get uninitialized memory and it shows up in `--explain`.
- `type Name = T;` names a type: `Name` and `T` are the same type, as with C's `typedef` (`type VkBuffer = u64;`).
- Module-level mutable state uses `pub var` or `var`, must be initialized at compile time, and is uniform.

### 4.1 Functions

```
fn add(a: u32, b: u32) -> u32 { return a + b; }

spmd fn shade(n: varying f32x3, l: uniform f32x3) -> varying f32 {
    return max(dot(n, l), 0.0);
}
```

- `fn` runs once, with no lanes. It is the host and scalar code.
- `spmd fn` runs across a gang. It can be called from `spmd fn` or `kernel` code. `fn` code can call it directly if every one of its parameters is `uniform`; it then runs on one gang on the calling thread. To spread work across cores, use `cpu.dispatch` with a kernel.
- `fn` can be called from SPMD code only with uniform arguments, and it runs once for the gang. To call a helper per lane, declare it `spmd fn`.
- Passing a uniform argument to a `varying` parameter broadcasts it.
- A function with a return type must return on every path (L0207). A `switch` returns on every path when each of its cases does and it has a `default` or, on an enum, a case for every value.
- There is no overloading and no default argument value. Recursion is a compile error in `spmd fn` and `kernel`, which keeps stack size statically known. In `fn` it is allowed.
- Multiple return values: `fn divmod(a: u32, b: u32) -> (u32, u32) { return (a / b, a % b); }`, destructured with `let (q, r) = divmod(a, b);`, or with `var (q, r) = divmod(a, b);` when the names are to change. Every name of a pattern is a `let`, or every one a `var`; `_` drops an element. A tuple value is written `(a, b)` and has at least two elements; `(a)` is just a parenthesized `a`.

### 4.2 Kernels

A kernel is an entry point that is dispatched over a grid. Each grid point is one lane. The same kernel compiles for the CPU and for SPIR-V.

```
kernel blur(res: BlurRes, radius: u32) grid(2) group(8, 8) {
    let p = global_id.xy;           // varying u32x2
    ...
}
```

- Kernel parameters are always uniform; they come from the dispatch.
- `grid(n)` sets the dimensionality (1–3). `group(...)` sets the workgroup size, with one positive constant per dimension (L0210).
- In a `grid(1)` kernel, `global_id.x` is contiguous across the gang, so `a[global_id.x]` is a vector load.
- A kernel is never called directly (L0027). `cpu.dispatch(&pool, k, count, args…)`, `gpu.run(&frame, k, groups, args…)` and `gpu.compute_pass(&graph, "name", k, accesses…)` take the kernel itself, and check `args…` against its parameters.
- Built-ins: `global_id`, `local_id` (varying `u32x3`; unused dimensions are 0); `group_id`, `group_count` (uniform `u32x3`); `lane_id` (varying u32); `subgroup_id` (uniform u32: which gang within the workgroup); `lane_count`.
- On the CPU, a dispatch splits the grid across a thread pool. Each worker runs `lane_count` consecutive grid points per gang. Workgroup barriers and `group_shared` memory are emulated per group.
- On a GPU, `lane_count` is fixed for each pipeline through a required subgroup size (Vulkan 1.3 `subgroupSizeControl`).

### 4.3 Structs, packed structs, enums

```
struct Particle {
    pos: f32x3,
    vel: f32x3,
    flags: Flags,
}

packed struct Flags : u8 {          // fields from the least-significant bit up
    alive: u1,
    kind:  u3,
    team:  u4,                      // widths must add up to exactly 8
}

enum Op : u3 { add, sub, mul, div, load, store }   // values 0.. unless assigned
```

- `struct` layout is C layout. It is identical on the CPU and in SPIR-V (scalar block layout), so one definition serves both.
- The field widths of a `packed struct` must add up to exactly the width of its backing type. Unused bits are named `_`: `_: u3`.
- `==` and `!=` compare two values of one packed struct, bit for bit, as comparing their backing integers does; bits named `_` count too (a literal leaves them 0). `flags == { alive = 1, kind = 2, team = 3 }` and `flags != { .. }` work, since the literal takes the other side's type. There is no `<`, and a plain `struct` has neither (L0206).
- A field of a packed struct reads and writes as its declared type. `f.kind = 9;` is a compile error because 9 does not fit in `u3`.
- An enum has an explicit backing type, and every listed value must fit in it.
- A struct literal names every field: `P{ x = 1.0, y = 2.0 }`. A missing field is L0213. Padding fields named `_` in a packed struct may be left out.
- A struct field may have a default: `kind: Kind = KIND_B`, `up: f32x3 = f32x3(0.0, 1.0, 0.0)`, `title: []const u8 = "untitled"`. It is a number, bool, enum value, vector, matrix, string (`[]const u8`) or `null`, known at compile time (it may name a `const` or call a function), and a literal may leave that field out. Structs, arrays and other slices have no defaults yet (L0200).
- A field may carry attributes, `@range(0.0, 10.0) @hidden power: f32`: the stage attributes of §9.4, or metadata that reflection reads (§11.1).
- A literal ending in `..` leaves out any fields: each takes its default, or zero (every bit 0), as C's `= { ... }` does. `VkBufferCreateInfo{ size = 1024, usage = BITS, .. }` gets its `sType` default and a null `pNext`.

#### Tagged unions

```
union Action : u8 {                  // the tag type is optional (u8, or u16 past 256 variants)
    none,                            // a variant that carries nothing
    move: Move,
    rename: Rename,
    delete: u64,
}

let a = Action{ move = { id = 7, delta = d } };   // one variant and its payload
let b: Action = .none;                            // or Action.none
history[n] = { delete = id };                     // typed by context, like a struct literal

switch (a) {                                      // by value: m is a Move
    case .move(m): { apply(m.delta); }
    case .rename(r): { log(r.name); }
    case .none, .delete: { }
}
switch (&history[i]) {                            // by pointer: m is a *Move into the union
    case .move(m): { m.delta.y = 0.0; }
    default: { }
}
if (tag_of(a) == .move) { ... }                   // tag_of gives an Action.Tag
```

- A `union` is a tag and one payload at a time: a variant is `name` (nothing) or `name: T`. `union` is a keyword only where it starts such a declaration.
- **Layout**: the tag (an unsigned integer, `u8` unless written) at offset 0, then every variant's payload at one offset, the tag's size rounded up to the largest payload alignment; the size is rounded to the union's alignment. `size_of` and `align_of` give it; it is the same on the CPU and in SPIR-V. A value built in Lane has zeros everywhere else.
- **Values**: `U{ variant = payload }` names exactly one variant (L0213 for none, two, `..`, or a variant that carries nothing); `U.variant` and `.variant` are the variants that carry nothing. Struct-literal rules of §4.3 apply, so `{ move = { .. } }` works where a `U` is expected. Memory that is all zeros (as `mem.alloc` gives it) holds the first variant with a zero payload.
- **Reading** is only by `switch`: a payload is not a field (L0212). A case names variants (`.v`, `U.v`); a case of one variant may take its payload, `case .v(x):`. On a union value, `x` is a copy of the payload; on a pointer to a union (`switch (&u)`, or a `*U` / `*const U`), `x` is a pointer to the payload inside it (`*const` for a `*const U`), so the case can change it in place. A switch on a union must handle every variant or have a `default` (L0221), and then counts as returning when its cases do (§4.1).
- **`tag_of(u)`** (`u` a union or a pointer to one) is its tag, of the enum `U.Tag`, which has a member per variant, numbered in order from 0. It compares with `.variant`, and prints its name in an f-string.
- Unions are values like structs: assigned, passed, returned, stored in arrays, slices and other structs and unions, and constants and module variables (a module variable's payload pointers are relocated in executables). `==` does not compare them.
- **Not yet:** a varying union (one per lane) in SPMD code (L0102): a kernel reads a union with a uniform index (`cmd[0]`), or keeps its parts in separate arrays.

#### Literals typed by context

Where the type a value must have is already known, a struct literal can leave out its type name and an enum value its enum, as C++'s `f({ .image = img })` does:

```
// instead of gpu.ImageBarrier{ ..., old_layout = gpu.Layout.discard, ... } and gpu.ImageRegion{ .. }
gpu.barrier(dev, cmd, [], [
    {
        image = img,
        dst_stages = { copy = 1, .. },
        dst_access = { copy_write = 1, .. },
        old_layout = .discard,
        new_layout = .copy_dst,
        ..
    },
]);
gpu.copy_buffer_to_image(dev, cmd, gpu.range(staging, 0, len(texels)), img, { .. });
let s = gpu.sampler(.linear, .clamp);

let b: Barrier = { image = 3, old_layout = .general, new_layout = .general, access = {} };
if (layout == .discard) { return .initial; }
switch (layout) { case .initial, .general: { ... } default: { ... } }
```

- `{ name = value, .. }` is a struct literal of the struct (or packed struct, or resources) type expected where it stands. It follows every rule of `T{ ... }`: each field named once, the others given defaults or left to `..`.
- `.member` is the value `member` of the enum expected where it stands.
- The expected type comes from: a function's parameter (also of `std` builtins such as `gpu.sampler(.linear, .clamp)`); a field in a struct literal; the element of an array literal whose element type is known (from where the array goes, or from an earlier element: `[Layout.general, .discard]`); the target of an assignment; `let`, `var` and `const` with a declared type; a field's default; `return` (and each element of a returned tuple); the other side of `==`, `!=`, `<`, `<=`, `>` and `>=`; and the value of a `switch`, for its `case` values.
- Anywhere else (`let x = .discard;`, `[.a, .b]` with no element type, an operand of `+`) the type cannot be inferred: L0234, "cannot infer the type of '.discard' here; write the type". It is also L0234 when the expected type is not a struct or an enum (`let n: u32 = .discard;`).
- An enum value the enum does not have is L0235, whether written `E.member` or `.member`: "Layout has no member 'discrad'; did you mean 'discard'?".
- Each literal has exactly one meaning, fixed by the type checker. Names are never imported into scope: functions, types and constants from another module are always written `module.name` (`gpu.barrier`, `gpu.Layout`), so a reader and `grep` find the same thing the compiler does. Only a literal's own type name is left out, and only where the type is checked.
- Why a bare `{` and not Zig's `.{`: in Lane's grammar a `{` in an expression can only be a literal. A statement that begins with `{` is a block (a struct literal there would be an unused value anyway), and every other block follows a keyword and a parenthesized header (`if (c) {`, `for (...) {`) or a declaration, so the parser never has to guess.

### 4.4 Imports and modules

- A **module is a directory**. Every `.lane` file in it shares one namespace. File order does not matter.
- `import std.math;` makes the module available as `math`. `import std.math as m;` renames it. Imports form a DAG; a cycle is an error.
- Each file states the imports it uses. Several files of one module may import the same module under the same name.
- `pub` exports a declaration. Everything else is private to the module.
- There are no headers. The compiler extracts each module's interface (its `pub` signatures and types) and hashes it. A dependent module is only re-checked when that hash changes.

---

## 5. Expressions and operators

### 5.1 Arithmetic

| Operator | Integers | Floats |
|---|---|---|
| `+ - *` | wrap modulo 2^N | IEEE |
| `+\| -\| *\|` | saturate | not allowed |
| `/ %` | truncating; dividing by 0 gives 0, and `x % 0` gives `x` | IEEE |
| `<< >>` | shifting by ≥ the width gives 0 (`>>` on a signed value fills with the sign) | not allowed |
| `& \| ^ ~` | bitwise | not allowed |

- Both operands of a binary operator must have the same type after implicit widening (§5.3).
- Floats: every target computes the same bits (the interpreter, x86 and the GPU), with no reassociation. **A product written directly as an operand of `+` or `-` is fused**: `a * b + c`, `c + a * b`, `a * b - c`, `c - a * b`, `acc += a * b` and `acc -= a * b` are each one multiply-add rounded once, `fma(a, b, c)` (with `-a` or `-c` for the minus forms), for `f32` and `f64` scalars and vectors. When both operands of `+` or `-` are products, the left one is fused (`a*b + c*d` is `fma(a, b, c*d)`). The rule is syntactic and Lane applies it itself, so it never depends on a driver: x86 uses FMA3 (`vfmadd`), SPIR-V an explicit `Fma`. To round a product on its own, name it: `let p = a * b; p + c`. `dot(a, b)` is a fused chain: the first product, then `fma` per element (`fma(a.z, b.z, fma(a.y, b.y, a.x * b.x))`); `length` and `normalize` use it. Constant expressions are folded as before. Fusing is one rounding instead of two, so it is also the more accurate result. `fast { … }` blocks additionally allow reassociation and reciprocal approximations inside the block only.
- `min(a, b)` and `max(a, b)` on floats return the other operand when one is NaN; otherwise `min` is `b < a ? b : a` and `max` is `b > a ? b : a`. `clamp(x, lo, hi)` is `min(max(x, lo), hi)`. Every target computes exactly this.
- `fract(x)` is `x - floor(x)`, so it is never negative: `fract(-1.25)` is 0.75. Just below 0 it rounds to 1.0 (`fract(-1e-10)`), and infinities give NaN. Every target gives the same bits.
- `atan2(y, x)` is the angle in radians of the point `(x, y)`, from -π to π, with C's argument order and C's special cases on every target: `atan2(0.0, -1.0)` is π and `atan2(-0.0, -1.0)` is -π, two infinities give the diagonals, and a NaN gives NaN. Denormal `f32`s count as zeros.
- Both take a float scalar or vector (`atan2` two of one type) and work element by element. `atan2` of `f64` does not compile for the GPU (L0601): Vulkan has no `f64` version.
- The bits of a NaN (its sign and payload) are unspecified; only `bitcast` can see them.
- Denormals are flushed to zero for `f32` and `f16` on every target (the MXCSR FTZ/DAZ bits on CPU, `DenormFlushToZero` in SPIR-V). This avoids a well-known cliff where CPU work slows down dramatically. `f64` keeps denormals.
- Comparisons `== != < <= > >=` produce `bool`. Comparing varying values gives a varying `bool`, which acts as a mask. Comparing small vectors gives a vector of `bool` (`boolx3`), and `select` accepts one element-wise.
- `&&` and `||` short-circuit when the left operand is uniform. When it is varying, both sides are evaluated (masked): a branch per lane would cost the same anyway.
- On vectors of `bool` (`p >= lo && p <= hi`), `&&`, `||` and `!` work element by element and give a vector. Both sides are always evaluated, in `fn` code too: the elements may disagree, so there is no one answer to skip the right side on. So a vector and a single `bool` do not mix (L0206), since `i < n && v < w` would read as if it guarded the right side: write `boolx3(b) && v`. A condition is one `bool` (L0208): combine the elements (`v.x && v.y`), or choose per element with `select`.

### 5.2 Bits

```
let w: u32 = ...;
let op:  u7  = w.bits[0..7];          // constant bounds: result width is 7
let b:   u1  = w.bits[31];            // a single bit
let f:   u5  = w.bits[off +: 5];      // runtime offset, constant width 5
let imm: u8  = w.bits[20..32];        // ERROR L0201: slice is u12, does not fit in u8
let imm: u8  = trunc(u8, w.bits[20..32]);  // explicit narrowing is fine
let hi:  u12 = concat(rd, op);        // u5 and u7 give u12; the first argument is the high bits
w.bits[7..12] = rd;                   // insert; rd must convert implicitly to u5
```

- `x.bits[a..b]` (half-open, LSB = 0) needs compile-time `a` and `b`, and gives `u(b-a)`.
- `x.bits[o +: n]` needs a compile-time `n`. `o` may be a runtime value. Bits beyond the width read as 0.
- `concat(a, b, …)` gives an unsigned integer whose width is the sum of the arguments' widths, which must be at most 64.
- Built-ins: `popcount`, `clz`, `ctz`, `bit_reverse`, `byte_swap`, `rotl`, `rotr`. `ballot(mask)` gives a `uniform u64` with one bit per lane.
- `popcount(x)`, `clz(x)` and `ctz(x)` take any sized integer (uniform or varying) and give a `u32`, counted in the width of `x`'s type. They are defined for every input: `clz(0)` and `ctz(0)` are the bit width (32 for `u32`, 64 for `u64`, 8 for `u8`), as x86's `lzcnt` and `tzcnt`. Every target computes the same: compile-time evaluation, the interpreter, x86 (`popcnt`, `lzcnt` and `tzcnt`, which every AVX2 CPU has; varying operands a lane at a time, as AVX2 has no vector forms) and SPIR-V (`OpBitCount`, `FindUMsb` and `FindILsb`, with 64-bit operands in two halves).
- Bitsets are a library, `std.bits` (§7.5), not a type: `bool` is one byte and `[]bool` one byte per element, so every element has an address and threads can write neighbouring elements without a race.
- On SPIR-V these lower to `OpBitFieldUExtract`/`OpBitFieldInsert`. On x86 they lower to shift and mask, or to BMI where the target table marks it as fast.

### 5.3 Conversions

| From → To | How |
|---|---|
| uN → uM, M ≥ N | implicit |
| iN → iM, M ≥ N | implicit |
| uN → iM, M > N | implicit |
| integer → narrower integer | `trunc(T, x)` (drops high bits) or `sat(T, x)` (clamps) |
| signed ↔ unsigned, same width | `bitcast(T, x)` |
| integer ↔ float | `T(x)`: rounds to nearest, ties to even; a float→int conversion saturates and NaN gives 0 |
| float → narrower float | `T(x)`: rounds to nearest, ties to even |
| any type → same-width type | `bitcast(T, x)`, checked at compile time; this also covers enum ↔ its backing type and packed struct ↔ its backing type |
| uniform → varying | implicit (broadcast) |
| bool → integer | `u1(b)`, then widen |
| literal → a specific type | `T(lit)`, for example `u1(0)`; it is checked to fit |

`T(x)` also accepts any conversion that is implicit, which is useful for stating a type. There are no other implicit conversions. Type arguments are passed as ordinary arguments (`trunc(u8, x)`). `<…>` appears only in type position, which keeps the grammar LL(1).

### 5.4 Precedence

From lowest to highest. Binary operators are left-associative, except comparisons, which do not associate at all: `a < b < c` is error L0014.

| Level | Operators |
|---|---|
| 1 | `\|\|` |
| 2 | `&&` |
| 3 | `== != < <= > >=` (non-associative) |
| 4 | `\|` |
| 5 | `^` |
| 6 | `&` |
| 7 | `<< >>` |
| 8 | `+ - +\| -\|` |
| 9 | `* / % *\|` |
| unary | `- ! ~ &` (address-of) |
| postfix | call `f(x)`, index `a[i]`, slice `a[lo..hi]`, part-select `a[o +: n]`, field `.x`, pointee `p.*`, struct literal `T{ … }` |
| primary | names, literals, `( … )`, array literal `[ … ]`, and the literals typed by context `{ … }` and `.member` (§4.3) |

Unlike C, the bitwise operators bind tighter than comparisons, so `x & mask == 0` means `(x & mask) == 0`.

Assignment (`= += -= *= /= %= &= |= ^= <<= >>=`) is a statement, not an expression, so `a = b = c` and `if (x = y)` cannot be written.

Operands and arguments are evaluated left to right. In an assignment, the target's address is evaluated before the value.

### 5.5 f-strings

```
io.print(f"{name}: {count} items in {ms:.2} ms\n");
ui.label(&gui, fmt.buf(tmp[..], f"fps {fps:.1}"));     // tmp: a [64]u8 on the stack
str.append(&b, f"[{id:08X}] {state}");                 // an enum prints its name
```

An f-string is text with holes: `f"text {value} text {value:spec}"`. It is not a value. It is the argument of a parameter marked `@fmt`, and the call runs once per piece: each run of text, and each hole formatted into a buffer on the caller's stack. Nothing is allocated, there are no varargs, and each hole is type-checked where it is written.

- **Holes** take integers, floats (`f16` to `f64`), `bool`, `[]const u8` (also `[]u8`) and enums, which print their member's name (a value with no name prints its number). Anything else is L0236. A hole's value must be uniform (L0102). `{{` and `}}` are braces; the text has a string's escapes.
- **Spec**: `[[fill]<|>|^][0][width][.precision][x|X]`. Numbers align right, everything else left, unless `<` (left), `>` (right) or `^` (centred) says otherwise; the fill is a space unless one character before the alignment names it (`{n:*>6}`). `0` pads a number with zeros after its sign. `.N` is a float's digits after the point (at most 100); without it a float prints as `io.print_float` does (9 significant digits). `x` and `X` print an integer in hexadecimal; a signed one prints its two's-complement bits. A spec that does not suit the type (`{n:.2}` on an integer, `{x:x}` on a float) is L0237. A width is at most 1024.
- **Sinks.** A parameter marked `@fmt` is a `[]const u8` that also takes f-strings; a function has at most one, and is a `fn` with a body. Its shape says what the call means (L0239 for anything else):
  - an **append sink** returns nothing, and runs once per piece, with its other arguments evaluated once: `io.print(@fmt s: []const u8)`, `str.append(b: *Builder, @fmt s: []const u8)`, `fmt.write(b: *fmt.Buf, @fmt s: []const u8)`;
  - a **slice sink**, `fn(out: []u8, @fmt s: []const u8) -> []const u8`, writes `s` at the front of `out` and returns what it wrote: the call writes the pieces one after another into `out`, and its value is all of them, `out[0..n]`. `fmt.buf(out, f"...")` is one, cutting the text at the end of `out`; `fmt.buf(mem.alloc(&arena, u8, 64), f"...")` keeps it in an arena.
- An f-string anywhere else (`let s = f"...";`, an argument without `@fmt`, a kernel or stage) is L0238.
- The formatters are Lane code in `std.fmt` (`int`, `uint`, `float`, `boolean`, `enum_name`, `pad`), which the compiler loads when a module declares a sink. Each hole's buffer is sized at compile time from its type and spec.
- Lexing: `f"` starts an f-string. A hole runs to the `:` or `}` that is outside any bracket of its own, so `{a[i]}`, `{f(x, y)}` and `{T{ x = 1 }.x}` work, and a hole may hold another f-string. A hole that is empty, or not closed before the line ends, and a lone `}` in the text are L0007.

---

## 6. Control flow

### 6.1 Uniform control flow

`if`, `while`, `for`, `switch`, `break`, `continue` and `return` behave as in C when their condition is uniform.

```
for (i in 0..n) { ... }            // half-open range; i is uniform
for (i in 0..n step 4) { ... }
while (cond) { ... }
switch (op) {                      // no fall-through
    case Op.add: { ... }
    case Op.sub, Op.mul: { ... }
    default: { ... }
}
```

A `switch` on an enum must handle every value or have a `default` (L0221). Such a switch covers every value, so a function whose cases all return needs nothing after it:

```
fn sides(s: Shape) -> u32 {
    switch (s) {
        case .circle: { return 0; }
        case .square: { return 4; }
        case .triangle: { return 3; }
    }
}
```

A value outside the enum (made with `bitcast`) reaches the end of such a function, which traps as `unreachable` does.

### 6.2 Varying control flow

| Construct | Meaning | Cost |
|---|---|---|
| `if (c)` with varying `c` | **always predicated**: both sides run under a mask | the sum of both sides, regardless of data |
| `if (any(c))`, `if (all(c))`, `if (none(c))` | a real branch on a uniform condition | the side taken |
| `while (c)` with varying `c` | runs until every lane has finished | the maximum over lanes; the compiler reports it |
| `break`, `continue`, `return` under a varying condition | turn lanes off | as above |
| `select(c, a, b)` | lane-wise choice, both sides evaluated | one blend |

Combining the two:

```
if (any(dist < radius)) {          // skip the work when no lane needs it
    if (dist < radius) {           // predicated: only the lanes in range write
        color += shade(p);
    }
}
```

### 6.3 `foreach`

```
foreach (i in 0..n) { out[i] = a[i] + b[i]; }
foreach (x in 0..w, y in 0..h) { ... }   // 2D
```

`foreach` spreads iterations across the gang: lane `k` takes `base + k`. The index is varying. Its pattern is `uniform + lane_id`, so memory accesses through it are contiguous. The tail is masked. In a multi-dimensional `foreach`, the first index is the contiguous one; the others are varying with no known pattern. The bounds must be uniform.

The loop itself is uniform control flow: every lane runs the same number of iterations, and only the last one is masked. `break` is therefore not allowed in a `foreach` (L0226); `continue` is. Uniform variables can therefore be updated inside a `foreach` body. The update runs once per gang-iteration; inactive tail lanes count as `false` in `ballot`, `any` and `active_count`.

On a GPU, `foreach` inside a kernel is a cooperative loop for the subgroup.

---

## 7. Memory

### 7.1 Access patterns

The compiler tracks the pattern of every index:

| Index | Access | Spelling |
|---|---|---|
| uniform | scalar load or store | `a[u]` |
| `uniform + lane_id` (from `foreach` or `global_id`) | contiguous vector load or store | `a[i]` |
| any other varying index | gather or scatter | **must** be written `gather(a, idx)` or `scatter(a, idx, v)` |

`a[v]` with an arbitrary varying `v` is error L0301 and suggests `gather`.

Bounds checks are on in debug builds. A failure traps with the lane index and the source location. In release builds, accesses inside `foreach` ranges are unchecked, and other accesses are checked unless `@unchecked` is written.

### 7.2 Aliasing

Slices and pointers passed as parameters to `spmd fn` and `kernel` are assumed **not to alias**. A parameter marked `@alias` opts out. In debug builds, the dispatch code checks that rw ranges passed to a kernel do not overlap.

### 7.3 Allocation

- There is no global allocator. Memory comes from an `Arena` (`std.mem`):
  ```
  fn setup(a: *mem.Arena, n: u32) -> []Particle {
      return mem.alloc(a, Particle, n);
  }
  ```
- A function can only allocate if it receives an arena. A hot function does not take one, so the signature alone proves it never allocates.
- `defer stmt;` runs `stmt` when the scope exits. It is the only scope-exit mechanism.

### 7.5 Bitsets (`std.bits`)

A table of flags, one bit per element, is a `bits.Bitset`: `u64` words and a capacity in bits. Bit `i` is bit `i % 64` of word `i / 64`; the bits past `cap` in the last word stay zero.

```
import std.bits;

var alive = bits.create(&arena, cap);       // zeroed, word_count(cap) words in the arena
var keys_words: [4]u64 = [0, 0, 0, 0];
var keys = bits.view(keys_words[..], 256);  // over words you own (in a struct, on the stack)
bits.set(&alive, i);                        // get, set, clear, put(&b, i, v), toggle
bits.and_into(&dirty, &alive);              // dirty &= alive, a word at a time
var it = bits.iter_and3(&alive, &visible, &has_mesh);
while (bits.next(&it)) { draw(it.index); }  // lowest first; one step per set bit
```

| Function | Meaning |
|---|---|
| `word_count(cap) -> u64`, `tail_mask(cap) -> u64` | the words that hold `cap` bits; the valid bits of the last one |
| `create(arena, cap)`, `view(words, cap)` | a set in an arena; a set over `words[0..word_count(cap)]` |
| `get`, `set`, `clear`, `put`, `toggle` | one bit |
| `clear_all`, `set_all` | every bit; `set_all` leaves the bits past `cap` zero |
| `copy_from(dst, src)`, `and_into`, `or_into`, `and_not_into` | word by word; where the sizes differ, `src`'s missing words count as zero and its bits past `dst.cap` are dropped |
| `count`, `any`, `none` | `count` is the sum of `popcount` over the words, the last one masked |
| `first_set(b, from)`, `first_clear(b, from)` | the lowest set (clear) bit at or after `from`, or `cap` |
| `iter(a)`, `iter_and(a, b)`, `iter_and3(a, b, c)`, `next(&it) -> bool` | walks the bits set in every operand with `ctz` and `m &= m - 1`; `it.index` is the bit |

Two threads that write bits of the same word race; give each thread whole words, or use `[]bool`. Lane has no packed bit arrays (`packed [N]u1`): a bit has no address, and a library type keeps that visible.

### 7.4 Workgroup memory

```
kernel reduce(...) group(256) {
    group_shared var tile: [256]f32;
    tile[local_id.x] = v;
    group_barrier();
    ...
}
```

- `group_shared` is allowed only in kernels.
- `group_barrier()` is a workgroup control barrier with acquire-release semantics on workgroup memory.
- For explicit scopes and semantics, use `barrier(scope, semantics)` and the atomics in §10.

---

## 8. Cross-lane operations

All of these work in `spmd fn` and `kernel` code on every target:

```
any(b) all(b) none(b) -> uniform bool
ballot(b) -> uniform u64
reduce_add / reduce_min / reduce_max / reduce_and / reduce_or (v) -> uniform T
prefix_add(v) -> varying T            // exclusive prefix sum
broadcast_first(v) -> uniform T       // value from the first active lane
extract(v, lane) -> uniform T
shuffle(v, idx) -> varying T          // idx varying
rotate(v, n) -> varying T             // n uniform
active_count() -> uniform u32
first_active() -> uniform u32
```

**Deterministic reductions.** The floating-point `reduce_add` and similar operations combine lanes in a fixed tree order by lane index. `std.reduce.sum(slice)` goes further: it reduces in canonical 64-element blocks, so its result is bit-identical on every target, whatever its `lane_count`.

---

## 9. Resources (GPU)

A `resources` block declares the data a kernel uses. The default model is bindless: buffers are device addresses and textures are indices into one global descriptor heap. When dispatched, a `resources` value is passed in push constants.

```
resources Sim {
    particles: []Particle,           // rw buffer: device address + length
    params:    *const SimParams,     // ro buffer
    albedo:    tex2d<f32x4>,         // sampled image
    out_img:   rwtex2d<f32x4>,       // storage image
    smp:       sampler,
}

kernel update(res: Sim, dt: f32) grid(1) group(64) { ... }
```

- Resource types: `[]T` and `[]const T`, `*T` and `*const T`, `tex1d/tex2d/tex3d/texcube<T>`, `rwtex1d/rwtex2d/rwtex3d<T>`, `sampler`, `accel` (a scene to trace rays through, §9.5).

### Textures and samplers

```
let img  = gpu.texture2d(f32x4, 640, 480);              // rwtex2d<f32x4>, zeroed
let smp  = gpu.sampler(.linear, .clamp);              // gpu.Filter, gpu.Wrap
store(img, u32x2(3, 4), f32x4(1.0));                    // write one texel
let t    = load(img, u32x2(3, 4));                      // read one texel
let c    = sample_lod(img, smp, f32x2(0.5, 0.5), 0.0);  // filtered read, normalized coordinates

let cmp  = gpu.sampler(.linear, .clamp, .greater_equal);       // a compare (shadow) sampler
let lit  = sample_cmp_lod(depth, cmp, uv, z + bias, 0.0);       // 2x2 PCF in one tap: 0..1
let quad = gather4_cmp(depth, cmp, uv, z + bias);               // the four comparisons, unfiltered
let d4   = gather4(depth, smp, uv, 0);                          // the four texels' component 0
```

- **Texel types:** `f32`, `u32` or `i32`, with 1, 2 or 4 components (`f32x4`, `u32x2`, ...).
- **Creation:** `gpu.texture1d/2d/3d(T, sizes...)` creates a zeroed texture and returns it writable. A writable `rwtexNd<T>` converts implicitly to the read-only, sampleable `texNd<T>`.
- **Values:** a texture or sampler is a 32-bit index into the descriptor heap. `bitcast` converts it to and from `u32`, so a kernel can choose a texture per lane.
- **Integer coordinates:** `load(t, p)` and `store(t, p, v)` take one integer component per dimension. Out of range, `load` gives zero and `store` does nothing, on every target.
- **Sampling:** `sample_lod(t, smp, uv, lod)` works on float textures only, with normalized coordinates. Textures have one mip level, so `lod` selects nothing yet.
  - Nearest filtering takes the texel containing `uv * size`.
  - Linear filtering weights the 2, 4 or 8 texels around `uv * size - 0.5`.
  - Wrap modes: `repeat`, `clamp` (to the edge texel) and `mirror`.
  - GPUs filter at limited sub-texel precision, so sampled results can differ from the CPU in low bits.
- **Shadow sampling:** a compare sampler, `gpu.sampler(filter, wrap, compare)` (a `gpu.Compare`; in std.gpu `SamplerDesc{ compare = true, compare_op = ... }`), compares each texel with a reference before filtering, which is hardware percentage-closer filtering. The texture is an ordinary `tex1d/tex2d/texcube<f32>` (on the GPU, a depth image); there is no separate shadow texture type, because comparison is a property of the sampler and the instruction, so a depth texture shares the sampled-image array with every other texture.
  - `sample_cmp_lod(t, smp, uv, ref, lod) -> f32` works in any code. Each texel in the filter's footprint passes when `ref OP texel` (Vulkan's order: `.greater_equal` passes when `ref >= texel`), and the passing weights are summed: nearest gives 0 or 1, linear gives the fraction of the 2x2 footprint that passes.
  - `sample_cmp(t, smp, uv, ref) -> f32` takes its level from the quad, so it is available where `sample` is (fragment stages and the `spmd fn`s they call; L0232 elsewhere).
  - The texture must hold `f32` (L0200); 3-D textures cannot be compared.
- **Gathers:** `gather4(t, smp, uv, c)` returns component `c` (a compile-time constant below the texel's component count) of the four texels bilinear filtering reads at `uv`, as a 4-vector of the texel's scalar type. `gather4_cmp(t, smp, uv, ref) -> f32x4` returns each one's comparison (0 or 1) instead. Both take `tex2d` or `texcube` and ignore the sampler's filter. The order is Vulkan's: with `x0 = floor(u * w - 0.5)`, `y0` likewise and `x1 = x0 + 1`, the components are `(x0, y1)`, `(x1, y1)`, `(x1, y0)`, `(x0, y0)`.
  - The names keep the `4` so they do not read as the memory `gather` (§10).
- **Compare samplers on every target:** the interpreter and native code implement all four (an f32 texture stands in for a depth image). A compare sampler is an error with `sample_lod` and `gather4`, and a plain sampler is an error with the compare builtins, in the interpreter; on the GPU, Vulkan leaves both undefined. `lane test --gpu` runs dispatches that compare in the interpreter only, because `gpu.texture2d` makes color textures, which Vulkan does not compare (`tests/exe/gpu_stages` compare-samples a real depth target through std.gpu).
- **Generic names:** in an expression, a texture type name followed by `<` is a type, as in `bitcast(rwtex2d<u32>, i)`. These are the only generic types.
- Every struct reachable from a resource uses scalar block layout, which is identical to the CPU layout.
- **Classic bindings:** writing `@binding(set, n)` on a field turns that resource into a classic descriptor. This is for interop with existing pipelines.
- **Outputs:** the compiler emits SPIR-V, a reflection JSON file, and a C header with matching structs and a push-constant layout for C and C++ hosts.

### 9.1 Kernels on the GPU

`lane spirv <dir>` writes one SPIR-V 1.6 module per kernel, and `lane build` writes the kernels of every `build.spirv` output. Each module comes with a reflection JSON file giving the entry point, the workgroup size, the lane count, and the push-constant layout.

How a kernel runs on the GPU:

- **Lanes and gangs:** one lane is one invocation, and a gang is one subgroup. The subgroup size is the project's `gpu_lane_count` (`--lanes`), fixed at pipeline creation with `requiredSubgroupSize` and full subgroups. A gang is a run of consecutive x positions, so the workgroup's x size must be a multiple of the lane count (L0602).
- **Parameters:** they are one push-constant block in scalar block layout, the CPU layout. A slice is `{ u64 address, u64 length }` and a pointer is a `u64` device address, read and written through `PhysicalStorageBuffer` pointers. Devices need `bufferDeviceAddress` and `scalarBlockLayout`, plus 8- and 16-bit storage when those types are used.
- **Varying control flow:** a kernel or stage branches where the result is the same as with masks: the invocations a varying `if` leaves out do not run it. Where something needs them (a reduction, `foreach`, a derivative or barrier under a varying condition), the kernel or stage runs masked: every invocation stays active, and a masked load or store becomes a small branch around that one access. A vote that only skips work (`if (none(alive)) { break; }`) costs nothing where lanes branch (spec/ir.md, "A kernel's GPU copy").
- **Cross-lane operations:** these are subgroup operations. Reductions use a butterfly of shuffles in the same tree order as the CPU, so float results match bit for bit. A float `prefix_add` adds in lane order.
- **Defined behaviour:** division by zero, `MIN / -1`, oversized shifts, and float-to-int conversions are guarded, so they give the same results as on the CPU. Integers of other widths are wrapped after every operation.
- **Floats:** float arithmetic is decorated `NoContraction`, and f32 denormals flush to zero (`DenormFlushToZero`).
- **Exact results:** integer arithmetic, bits, conversions, comparisons, `min`/`max`/`clamp`, `floor`/`ceil`/`round`/`fract`, `abs`, float `+ - *`, `dot`, `cross`, and matrix products give the same bits on the GPU as on the CPU. `dot`, `cross` and matrix products are written out as separate rounded multiplies and adds in a fixed order, so they never fuse. Reductions give the same bits too.
- **Bounded results:** float division and `%`, `sqrt`, `length`, `normalize`, `sin`, `cos`, `tan`, `exp`, `log`, `pow` and `atan2` are only bounded by Vulkan. For example, f32 division is within 2.5 ULP. GPU results can differ from the CPU's correctly rounded ones in the last bits.
- **Conflicting writes:** when several lanes `scatter` to the same element, one of them wins, and which one is unspecified. The same holds for two gangs writing the same address. Atomics (§10.1) run in an order the GPU picks.
- **Aggregates:** a matrix in memory (a parameter, a struct field, an array element) is an array of its columns, Lane's layout, converted to an `OpTypeMatrix` when loaded. An array value indexed at run time is a select over its elements; on every target, an array of up to 16 elements indexed with a varying index (or a varying array) is lowered that way already.
- **Textures and samplers:** these use descriptor set 0, which `runtime/gpu` binds for every kernel. The three bindings below are runtime arrays indexed by the texture's or sampler's value. A per-lane (varying) index is marked `NonUniform`. A lane that is off never uses its own texture or sampler, which may be any bits there (`if (row.map != 0) { sample(bitcast(tex2d<f32x4>, row.map - 1), ...) }` is safe): `load`, `store`, `sample_lod`, `sample_cmp_lod` and the gathers get a small branch around them, as masked loads do, and `sample` and `sample_cmp`, whose level of detail comes from the quad, run on those lanes with the handle of the first lane that is on (and not at all when none is). A uniform handle that every lane has (a parameter, or read from memory outside any varying condition) needs none of this, and must be valid. One read from memory under a varying condition, or passed by a caller that did so, is treated like a varying one, unless every lane can read it (below).
- **Uniform data behind a pointer:** once every lane of a kernel, stage or `spmd fn` has read through a uniform `*T`, at its start and under no varying condition, the pointer is known to be valid. Lanes that are off then read the other fields of that `T` too, and in the `spmd fn`s it is passed to, so what they hold is defined. A pointer that may be null, a slice's element and a pointer read from memory stay masked, and so does a field that decides an `if` or a loop.
  - binding 0: sampled images;
  - binding 1: storage images, declared without a format, so an `rwtex2d<f32x4>` may be any float image (`RGBA16F`, `RGBA8`, ...): a store converts to the image's own format. Stores need `shaderStorageImageWriteWithoutFormat`, which `std.gpu` requires, and loads through an `rwtex` need `shaderStorageImageReadWithoutFormat`, which it turns on where the GPU has it;
  - binding 2: samplers.

  `sample_cmp`/`sample_cmp_lod` are `OpImageSampleDref{Implicit,Explicit}Lod`, `gather4` is `OpImageGather` and `gather4_cmp` is `OpImageDrefGather`, all on binding 0's image type (`Depth` 0: whether a read compares is decided by the instruction, not the type).
- **Not supported yet (L0601):**
  - cube textures;
  - local arrays, and locals whose address is taken;
  - module variables, and string and array constants;
  - vectors of more than 4 elements, and indexing an array value of more than 64 elements at run time;
  - `bf16`, and saturating 64-bit arithmetic.

  Bounds checks are not performed on the GPU yet.

### 9.2 Vulkan, explicitly

A program can drive the GPU itself: `std.vk` is Vulkan 1.3, called directly, and `std.gpu` gives that code what the compiler knows about a kernel. Nothing is cached, allocated or waited on for the program; pipelines, memory, command buffers, barriers and synchronization are its own (`examples/raytracer/vulkan.lane` does all of it).

- **`std.vk`** is generated from `vk.xml` by `tools/vkgen` (1.0 to 1.3 core, `VK_KHR_surface`, `VK_KHR_swapchain`, `VK_KHR_win32_surface`). Names are C's: `vk.vkCreateBuffer`, `vk.VkBufferCreateInfo`, `vk.VK_FORMAT_R8G8B8A8_UNORM`; a member named like a Lane keyword ends in `_` (`type_`).
  - Handles are `u64` (`VK_NULL_HANDLE` is 0); enums and flags are integer types with constants, combined with `|`.
  - Structs have C's layout (`tests/run/vk_layout.lane` checks every size and alignment). `sType` defaults to the struct's own value, so a literal ends with `..` for the rest: `vk.VkBufferCreateInfo{ size = n, usage = u, .. }`.
  - Unions are a struct holding the largest member; function pointers are `*const void`.
  - Commands are `@link("vulkan-1")` externs: executables link `vulkan-1.lib` from the SDK in `VULKAN_SDK`, and `lane run` loads `vulkan-1.dll`.
- **`gpu.spirv(kernel)`** is the kernel's SPIR-V (`[]const u32`) at the project's `gpu_lane_count`, built into the program: the `pCode` of `vkCreateShaderModule`. Executables carry it in their constant data; there is no file to load.
- **`gpu.kernel_info(kernel)`** is a `gpu.KernelInfo`, all known at compile time:
  - `name`, the entry point (`name.ptr` is the `pName`);
  - `group`, the workgroup size;
  - `push_size`, the push-constant bytes (a multiple of 4);
  - `lanes`, the `requiredSubgroupSize` (with `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`).
- **`gpu.push_constants(kernel, args...)`** packs the arguments as the kernel reads them (§9.1) into a `[push_size]u8` for `vkCmdPushConstants`, checked against the kernel's parameters.
  - A slice or pointer parameter takes a `gpu.Buffer { address, size }`: a device address (`vkGetBufferDeviceAddress`) and a size in bytes. A slice's length is `size / size_of(T)`.
  - Other parameters take their own type, and must hold no slices or pointers (L0200): CPU addresses mean nothing on the GPU, so GPU memory is always a parameter of its own.
- The device needs what kernels use: `shaderInt64`, `bufferDeviceAddress`, `scalarBlockLayout`, `subgroupSizeControl` and `computeFullSubgroups` (plus 8- and 16-bit storage for those types).
- **Open:** element-typed device buffers (`gpu.Buffer` holds bytes); extension functions (`vkGetDeviceProcAddr` and an `extern "C" fn(...)` value can call them now, §12).

### 9.3 The GPU library (`std.gpu`)

`std.gpu` is Lane's graphics API: Vulkan's model behind Lane's own types, so a program does not depend on Vulkan and the device is made with exactly what Lane code needs. It is as explicit as Vulkan: nothing is created, cached, synchronized or freed for the program. It is written in Lane over `std.vk`; Vulkan is the only backend, and another would provide the same functions. `tests/exe/gpu_api` uses every part of it, and `examples/particles` runs one kernel on the GPU and the CPU and checks that they agree bit for bit.

- **What it decides.** `gpu.create_device(&arena, gpu.DeviceDesc{ .. })` picks a GPU (discrete first) that has everything the SPIR-V backend relies on (8-, 16- and 64-bit integers and storage, buffer device addresses, scalar block layout, required subgroup sizes, bindless descriptors with update-after-bind) and what the API offers (dynamic rendering, synchronization2, timeline semaphores, indirect draw counts, demote to helper invocation, host query reset). If none does, the error is `gpu.Error.no_gpu` and `gpu.message(dev)` names the missing feature. Every pipeline has one layout: set 0 is the bindless set (§9.1: sampled images, storage images, samplers) and there are 128 bytes of push constants for every stage. There are no descriptor sets, layouts or vertex input state to manage: a buffer is an address, an image or a sampler an index.
- **Memory up front.** The device and all its tables come from the arena given to `create_device`; `DeviceDesc` sets their capacities (`max_buffers`, `max_images`, ...). Each buffer and image is its own allocation, so programs make few, large ones.
- **Handles.** `gpu.Image`, `Sampler`, `Pipeline`, `CommandBuffer`, `Semaphore`, `Timestamps`, `Surface` and `Swapchain` are 32-bit handles (index and generation). The zero handle is "none"; a destroyed object's handle is refused (`Error.invalid_handle`) rather than reaching a freed object. In a command, a bad handle is an `expect` failure.
- **Buffers are ranges.** `gpu.create_buffer` returns a `gpu.Buffer` — the same `{ address, size }` that `gpu.push_constants` takes (§9.2) — carrying its handle as well. `gpu.range(b, offset, size)` is a part of one, used exactly like a whole one: in push constants, copies, index buffers and indirect arguments. `gpu.Memory` is `device`, `upload` (host-written; in VRAM when the GPU has a large host-visible heap) or `readback` (cached); `gpu.bytes` and `gpu.values(dev, b, T)` are the host's view of the last two.
- **Images.** `gpu.create_image` makes the image and one view over all of it; a `sampled` or `storage` image is written into the bindless arrays at `gpu.texture(img)`, which a kernel or stage takes as `bitcast(tex2d<f32x4>, gpu.texture(img))`. Samplers likewise: `bitcast(sampler, gpu.sampler_index(s))`. Layouts are `gpu.Layout`: `discard`, `general`, `read`, `target` (color and depth), `copy_src`, `copy_dst`, `present`.
- **Pipelines.** `gpu.create_compute_pipeline(dev, gpu.ComputeDesc{ code = gpu.spirv(k), info = gpu.kernel_info(k), .. })` requires the kernel's lane count with full subgroups. `gpu.create_graphics_pipeline` takes a vertex and a fragment stage's SPIR-V and entry point, color target formats and blending, depth state, cull mode, topology and sample count; viewport and scissor are dynamic.
- **Commands.** `gpu.begin(dev, cmd, gpu.Record.once or reusable)` binds the layout and bindless set; then `bind_pipeline`, `push` (bytes from `gpu.push_constants`), `dispatch`, `dispatch_indirect`, `begin_rendering` / `end_rendering` (dynamic rendering; color and depth `Attachment`s with load, store, clear and resolve), `set_viewport`, `set_scissor`, `bind_index_buffer`, `draw`, `draw_indexed`, `draw_indirect`, `draw_indexed_indirect`, `draw_indexed_indirect_count`, `copy_buffer`, `fill_buffer`, `copy_buffer_to_image`, `copy_image_to_buffer`, `write_timestamp`, `reset_timestamps`, and `barrier` with `gpu.MemoryBarrier`s and `gpu.ImageBarrier`s. Stages and accesses are packed structs of flags: `gpu.Stages{ compute_shader = 1, .. }`, `gpu.Access{ storage_write = 1, .. }`.
- **Synchronization.** `gpu.submit(dev, cmd, waits, signals)` on the one queue. Timelines (`create_timeline`, `wait`, `value`, `signal`) for everything; binary semaphores (`create_binary`) only for swapchains.
- **Presentation.** With `DeviceDesc.swapchain`: `create_surface_win32(dev, hinstance, hwnd)`, `create_swapchain` (mailbox when asked and offered, else FIFO; `old` is retired once the new one exists), `swapchain_images` (Images of the device: color targets, copy destinations, and storage images in the bindless arrays when the surface allows), `acquire` and `present` (`gpu.Acquire.ok`, `suboptimal`, `out_of_date`).
- **Results.** Creation functions return `(handle, gpu.Error)`; `gpu.describe(e)` and `gpu.message(dev)` say what happened, including the failed Vulkan call and its `VkResult`.
- **Not yet:** a compute-only queue, image views of part of an image, debug labels and object names (`VK_EXT_debug_utils` needs function-pointer values), pipeline caches, and sparse or shared memory.

### 9.4 Vertex and fragment stages

A `vertex` or `fragment` declaration is an entry point of a graphics pipeline, as a `kernel` is of a compute pipeline. Both are SPMD: a gang is a subgroup of vertices or of fragments. `vertex` and `fragment` are keywords only where they start a declaration (`vertex name(`), and `discard` only as a statement of its own, so all three stay usable as names.

```lane
struct Varyings {
    @position clip: f32x4,          // the clip-space position (in the fragment stage: the fragment's own position)
    uv:  f32x2,                     // Location 0, interpolated with perspective
    @flat material: u32,            // Location 1: integers are never interpolated
    @clip_distance planes: f32x2,   // optional: drawn only where every component is >= 0
}

struct Targets {
    @target(0) albedo: f32x4,       // the pipeline's first color target
    @target(1) normal: f32x2,
    @depth depth: f32,              // optional: replaces the rasterized depth
}

pub vertex gbuffer_vs(objects: []const Object, positions: []const f32x3, view: f32x4x4) -> Varyings {
    let o = gather(objects, instance_id);       // vertex_id and instance_id are varying u32s
    let p = gather(positions, vertex_id);       // vertex pulling: no vertex input state
    return Varyings{ clip = view * f32x4(p, 1.0), uv = p.xy, material = o.material };
}

pub fragment gbuffer_fs(objects: []const Object, positions: []const f32x3, view: f32x4x4, input: Varyings) -> Targets {
    if (input.uv.x < 0.0) { discard; }
    return Targets{ albedo = f32x4(input.uv, 0.0, 1.0), normal = f32x2(ddx(input.uv.x), 0.0), depth = 0.5 };
}
```

- **Parameters.** Every parameter is uniform and comes from the push-constant block, as for kernels, except a fragment stage's last parameter: its inputs, the vertex stage's outputs, per lane. `gpu.push_constants(stage, args...)` takes the uniform ones. The two stages of a pipeline share one block, so they take the same uniform parameters; `gpu.check_pipeline(vs, fs)` checks that at compile time, along with the inputs matching the outputs (L0231).
- **Interface (L0231).** A vertex stage returns a struct with exactly one `@position f32x4` field. Every other field is an output `Location`, counted in field order without the `@position`, so the same struct is the fragment stage's input. Fields are 32-bit floats or integers, alone or in vectors of 2 to 4; integers must be `@flat`; `@noperspective` interpolates in screen space. At most one field is `@clip_distance`, an `f32` or a vector of up to 4: one clip plane per component, the primitive clipped to where they are all at least 0 (SPIR-V `ClipDistance`; std.gpu enables `shaderClipDistance`); it takes no Location, and a fragment stage reads the interpolated distances. A fragment stage returns a struct of `@target(n)` fields (n from 0 to 7) and at most one `@depth f32`. Formats, blending and the depth test belong to the pipeline (`gpu.GraphicsDesc`), not the stage.
- **Built-ins (L0232 elsewhere).** Vertex stages: `vertex_id` (including the draw's vertex offset), `instance_id` (including its first instance) and `draw_id`. Fragment stages: `frag_coord: f32x4`, `front_facing: bool` and `sample_id`. All are varying. Pass them to the `spmd fn`s that need them.
- **`discard`** (fragment stages only): the current lanes become helpers (SPIR-V `OpDemoteToHelperInvocation`). They keep running, so their neighbors' derivatives stay defined, write nothing, and are off for the rest of the stage, as after a `return`.
- **Derivatives.** `ddx(v)`, `ddy(v)` and `fwidth(v)` (f32 and vectors of f32) and `sample(tex, smp, uv)` (the level of detail from the derivatives) are available in fragment stages and the `spmd fn`s they call (L0232 in kernels and vertex stages). Lane's control flow keeps every lane of a gang running (a varying `if` is predicated), so they are defined everywhere, also under varying control flow. What a lane that is off reads from memory, or from a texture of its own (§9.1), is undefined, though, and so is a derivative of it: take such derivatives of values every lane has.
- **The gang size is not fixed (L0233).** The GPU picks a stage's subgroup size, so `lane_count`, `lane_id`, `foreach` and the cross-lane operations that depend on lane counts or lane order (`reduce_*`, `prefix_add`, `ballot`, `broadcast_first`, `extract`, `shuffle`, `rotate`, `active_count`, `first_active`) are refused in a stage. `any`, `all` and `none` work. The same operations in an `spmd fn` a stage calls are refused when the stage is compiled (L0601).
- **Not callable.** A stage is never called by Lane code (L0027); it runs in a pipeline: `gpu.spirv(stage)` is its SPIR-V and `gpu.stage_info(stage)` its entry point and push-constant size (`gpu.StageInfo`).
- **SPIR-V.** Execution models `Vertex` and `Fragment` (`OriginUpperLeft`, `DepthReplacing` when it writes `@depth`); `Input`/`Output` variables with `Location`, `Flat` and `NoPerspective`; `BuiltIn` `Position`, `ClipDistance`, `FragDepth`, `VertexIndex`, `InstanceIndex`, `DrawIndex`, `FragCoord`, `FrontFacing` and `SampleId`. `lane spirv` and `lane build` write one module and a reflection JSON per stage. `tests/exe/gpu_stages` draws with them and checks every feature on the GPU.
- **Not yet:** running stages on the CPU (a reference rasterizer), mesh and task stages, and tessellation and geometry stages (not planned).

---

### 9.5 Ray queries

Hardware ray tracing, from any kernel or stage, as ray queries: a trace is an ordinary operation in the code that needs it. There are no ray generation, hit or miss stages and no shader binding tables. It is optional: `gpu.properties(dev).ray_queries` says whether the GPU has it, `create_device` turns it on where it exists, and a device without it is made as before. There, the functions that make acceleration structures, their buffers, and pipelines whose code traces return `gpu.Error.unsupported`.

```lane
kernel shade(scene: accel, rays: []const gpu.Ray, out: []f32) grid(1) group(64)
{
    let ray = rays[global_id.x];
    let hit = gpu.trace(scene, ray);        // the closest hit
    let dark = gpu.occluded(scene, ray);    // any hit: a shadow ray

    let q = gpu.ray_query(scene, ray);      // hit by hit: an alpha-tested surface
    while (gpu.proceed(q))
    {
        if (alpha_of(gpu.candidate(q)) > 0.5) { gpu.accept(q); }
    }
    out[global_id.x] = gpu.committed(q).distance;
}
```

- **`accel`** is an opaque scene, 8 bytes, that a kernel or stage takes as a parameter or reads from memory. The host makes one with `gpu.scene(dev, tlas)`. What its bits mean is the backend's business (a device address on Vulkan). It must be uniform in a trace: every lane traces through the same scene (L0102), each with a ray of its own.
- **`gpu.Ray`**: origin, direction (any length; distances are in units of it), `t_min`, `t_max`, an 8-bit `mask` (instances that share no bit with it are skipped) and `gpu.RayFlags` (`opaque`, `non_opaque`, `first_hit`, `cull_back`, `cull_front`, `cull_opaque`, `cull_non_opaque`).
- **`gpu.Hit`**: `hit`, `distance`, `instance` (index), `id` (`Instance.id`), `geometry`, `triangle`, `barycentrics` (of the second and third vertex), `front`, and the instance's `object_to_world` and `world_to_object` (`f32x4x3`). Without a hit all of it is zero. The front is the side that `cross(b - a, c - a)` points to, in object space.
- **`gpu.trace`** and **`gpu.occluded`** take every triangle as opaque. They are Lane code over the operations below.
- **The loop.** `gpu.proceed(q)` runs until the lane's trace meets a triangle that is not opaque (true) or is over (false). `gpu.candidate(q)` is that triangle; `gpu.accept(q)` makes it a hit, and doing nothing rejects it. A triangle may be offered more than once. `gpu.stop(q)` ends the trace. `gpu.committed(q)` is the closest hit accepted so far; opaque triangles are accepted by themselves.
- **Lanes.** Each lane has its own query, and an operation acts only on the lanes that are on; the others get `false` or a zero `Hit`. In `while (gpu.proceed(q))` a lane that is done waits for the rest of its gang, and its query is not stepped again.
- **A query is not a value.** It lives in the `let` that starts it. It cannot be a `var`, copied, stored, passed or returned (L0240); pass the `gpu.Hit` instead.
- **GPU only.** In a plain `fn` a trace is L0104, and `cpu.dispatch` of a kernel that traces is an error (L0706 in `lane build`, a failure in `lane run` and `lane test`).

**Building scenes** (`std/gpu/ray.lane`) is explicit: the program asks for sizes, provides the memory and the scratch memory, records builds and puts barriers between them.

- `gpu.Blas` holds the triangles of one mesh: up to 64 `gpu.Triangles` (positions, optional 16- or 32-bit indices, `opaque`), named by `Hit.geometry`. `gpu.blas_sizes(dev, desc)` gives `gpu.AccelSizes { memory, build_scratch, update_scratch }`; `gpu.create_blas(dev, range)` puts one in a range of a buffer with usage `accel` (at a multiple of `gpu.ACCEL_ALIGN`); `gpu.build_blas(dev, cmd, blas, desc, scratch)` builds it. Vertex, index and instance buffers need usage `accel_input`; scratch needs `storage` and a multiple of `Properties.scratch_align`.
- `gpu.update_blas(dev, cmd, src, dst, desc, scratch)` refits to moved positions (a skinned mesh), in place when `src` is `dst`. It needs `BuildFlags.allow_update` in the build too.
- Compaction, after a build with `allow_compaction`: `write_compacted_size`, submit and wait, `read_compacted_sizes`, `create_blas` with that much memory, `compact_blas`. The copy has a `BlasRef` of its own.
- `gpu.Tlas` holds instances. `tlas_sizes`, `create_tlas`, `build_tlas(dev, cmd, tlas, records, count, flags, scratch)` and `update_tlas` read `gpu.InstanceRecord`s, whose layout belongs to `std.gpu`: make them with `gpu.instance(gpu.Instance{ transform, blas = gpu.blas_ref(dev, b), id, mask, flags })` on the CPU, or with `gpu.instance_spmd` in a kernel.
- Barriers: `gpu.accel_to_accel()` between builds, `gpu.accel_to_shader(stages)` before tracing, `gpu.shader_to_accel()` after a kernel writes positions or records. They are ordinary `MemoryBarrier`s over the stage `accel_build` and the accesses `accel_read`, `accel_write` and `accel_input`.
- `destroy_blas` and `destroy_tlas` free the handle (`DeviceDesc.max_accels` at once); the memory stays the program's.

`tests/exe/gpu_rays` uses all of it and compares every hit with a tracer on the CPU. **Not yet:** geometry other than triangles, motion blur, opacity micromaps, indirect builds.

## 10. SPIR-V and atomics

### 10.1 Atomics, threads and memory model

On the CPU, in `fn` code (and with uniform values in SPMD code), `std.cpu` has atomics on `u32`, `i32`, `u64` and `i64` in memory, and threads:

```
let head = cpu.atomic_load(&ring.head, .acquire);
cpu.atomic_store(&ring.tail, tail + 1, .release);
let before = cpu.atomic_add(&counter, 1, .relaxed);         // the old value
let old = cpu.atomic_exchange(&state, IDLE, .acq_rel);
let (seen, swapped) = cpu.atomic_cas(&state, IDLE, BUSY, .seq_cst);

let t = cpu.spawn(&arena, mix_loop, &audio, device);         // mix_loop(&audio, device) on a new thread
...
cpu.join(t);
```

- `cpu.Order` is `relaxed`, `acquire`, `release`, `acq_rel` or `seq_cst`. On x86 a load is plain (acquire) and a store too (release) unless `seq_cst` (a locked exchange); `add`, `exchange` and `cas` are locked instructions, full fences. The pointer must be aligned to the value (L0200 for another type, L0303 for a store through `*const`, L0102 for a varying value).
- `cpu.spawn(&arena, f, args...)` checks `args` against the `fn` `f` (not an `spmd fn`, kernel, extern or generic function), copies them into the arena, and runs `f(args...)` on a new thread with Lane's context: f32 denormals flushed, as on every Lane thread. It returns a `cpu.Thread`. `cpu.join(t)` waits for it; a failure in the thread (an `expect`, a bounds check) fails the program there, with the thread's message.
- `lane run` runs threads for real, one at a time: the interpreter hands over between them at C calls, joins and every few thousand instructions, so a thread spinning on an atomic lets the others go on. Executables run them in parallel.
- `cpu.atomic_*` take uniform values: one atomic for the gang (L0102 for a varying one). Per-lane atomics are the SPMD forms below.

In `spmd fn` and `kernel` code, on every target (the interpreter, x86 and the GPU), the atomics are per lane: each lane that is on does its own read-modify-write, and gets its own old value. Addresses and values may be uniform or varying:

```
kernel compact(xs: []const u32, count: []u32, list: []u32) grid(1) group(64) {
    let i = global_id.x;
    if (i >= len(xs)) { return; }
    if (keep(xs[i])) {
        let slot = atomic_add(&count[0], 1);        // every lane its own slot
        scatter(list, slot, i);
    }
}

atomic_add(&bins[v >> 4], 1);                        // a histogram: varying addresses
atomic_max(&tile.depth, d, .group, .relaxed);        // the scope and the order, together or neither
let (seen, swapped) = atomic_cas(&owner[cell], NONE, id);
```

```
atomic_add / atomic_min / atomic_max / atomic_and / atomic_or / atomic_xor / atomic_exchange
    (p: *T, v: T [, scope, order]) -> T                        // the old value, per lane
atomic_cas(p: *T, expected: T, desired: T [, scope, order]) -> (T, bool)   // the old value, swapped
T = u32 | i32 | u64 | i64          (min and max compare signed for i32 and i64)
scope = .subgroup | .group | .device                          (default .device)
order = .relaxed | .acquire | .release | .acq_rel             (default .relaxed)
```

- **Per lane.** `atomic_add(&count[0], 1)` with a uniform address adds once for every lane that is on. The result is always varying. In `fn` code, use `cpu.atomic_*`; these are refused there (L0104).
- **The pointer** is to a `u32`, `i32`, `u64` or `i64` (L0200), not `*const` (L0303), in a buffer or in `group_shared` memory, aligned to its size. `&a[i]` and `&a[i].field` are addresses, not reads, so `i` may be any varying index there (L0301 still applies to the indices' own reads, and to `&a[i]` anywhere else).
- **Scope and order** are written as `.name` literals, both or neither (L0028; another name is L0235, a value that is not a literal L0218). There is no `.seq_cst`: GPU memory models have none (L0235). `.acq_rel` orders the lane's other memory accesses around the atomic at that scope; `.relaxed` only makes the read-modify-write itself atomic.
- **Order between lanes.** The interpreter and x86 run the lanes one at a time in lane order (x86: `lock xadd`, `xchg`, a `lock cmpxchg` loop for min, max, and, or, xor), gangs in order, so `lane test` and `lane test --native` are deterministic and bit for bit: the first lane that is on wins every race (`tests/run/atomics_order.lane`). The GPU runs them in an order it picks.
- **`lane test --gpu`.** Sums, minimums, maximums and bits come out the same in any order, so a kernel whose atomics' results are not used (a histogram) is compared bit for bit. A kernel that uses an old value (compaction) or exchanges or compares-and-swaps is compared buffer by buffer as a multiset: the same elements, in any order. A test that needs more (who won a race) cannot pass on the GPU, except where every racer writes the same value.
- **SPIR-V.** `OpAtomicIAdd`, `OpAtomicSMin`/`UMin`, `OpAtomicSMax`/`UMax`, `OpAtomicAnd`/`Or`/`Xor`, `OpAtomicExchange` and `OpAtomicCompareExchange` on the PhysicalStorageBuffer pointer (or the Workgroup variable), under the lane's mask. Scope `Device`, `Workgroup` or `Subgroup`; semantics `None` for `.relaxed`, else `Acquire`, `Release` or `AcquireRelease` with `UniformMemory` (`WorkgroupMemory` for `group_shared`). A failed compare-exchange keeps only the acquire part. 64-bit atomics use `Int64Atomics` (the GPU's `shaderBufferInt64Atomics`, enabled where it has it).
- Not yet: `barrier(scope, order)` and `fence(scope, order)` (`group_barrier()` is the workgroup barrier), float atomics, and atomic loads and stores in SPMD code.

### 10.2 Direct SPIR-V intrinsics

Any SPIR-V instruction can be declared and called with full type checking:

```
extern spirv fn read_clock(scope: uniform u32) -> uniform u64
    = OpReadClockKHR [cap: ShaderClockKHR, ext: SPV_KHR_shader_clock];

extern spirv fn rotate_lanes(v: varying u32, d: uniform u32) -> varying u32
    = OpGroupNonUniformRotateKHR(scope: Subgroup) [cap: GroupNonUniformRotateKHR, ext: SPV_KHR_subgroup_rotate];
```

- The compiler gathers `OpCapability` and `OpExtension` from the intrinsics a module actually uses.
- On the CPU, calling an `extern spirv` function is a compile error unless the function also has an `@cpu` body.

### 10.3 Control hints

- `@unroll`, `@unroll(n)`, `@dont_unroll`, `@min_iterations(n)` on loops. These map to SPIR-V loop control on the GPU and are honoured on the CPU.
- `@flatten` / `@dont_flatten` on uniform `if` statements. These map to `OpSelectionMerge` flags.

---

## 11. Compile-time evaluation

- These are evaluated at compile time by the IR interpreter, and may call any function:
  - `const` initializers;
  - array lengths and `bits` bounds;
  - `comptime` arguments;
  - enum values and `case` values;
  - `grid`/`group` sizes;
  - `static_assert` conditions.

  For example, `const TABLE: [256]u32 = crc_table();`.
- A called function is checked and lowered on demand, before its turn in the checker.
- A compile-time expression may not use run-time values: locals, parameters, module variables, or lane and kernel built-ins (L0218).
- A failing `expect`, a bounds trap or another run-time error during evaluation is a compile error (L0229), located at the expression, with the place where it failed.
- A value computed with SPMD code is computed at two lane counts (4 and 16) and must agree. A constant cannot depend on `lane_count` (L0229).
- Constants that are not numbers (structs, arrays, slices, floats) are computed once and stored. `lane eval <dir> <name>` prints any constant's value.
- An array literal of constants is static data, like a string literal: a slice of it stays valid after the function that wrote it returns. An array literal with computed elements is a temporary that lives as long as the function.
- Generic code takes `comptime` parameters, including types:
  ```
  fn max(comptime T: type, a: T, b: T) -> T { return select(a > b, a, b); }
  ```
  Each distinct set of arguments is instantiated **once per program** and cached across builds. The body is type-checked per instance.
- `static_assert(cond, "message");`
- Each evaluation has a fuel limit (10 million IR instructions). A runaway evaluation is therefore an error (L0230), not a hang.
- `comptime for (i in lo..hi) { ... }` (with an optional `step`) is unrolled: its bounds are compile-time constants (L0218), and the body is checked and compiled once per value of `i`, with `i` a constant in each copy. Types may therefore differ between iterations (`meta.field_type(T, i)`). It unrolls at most 4096 times (L0205). `break` and `continue` cannot leave it (L0227); a mistake that is the same in every copy is reported once.
- `comptime if (cond) { ... } else { ... }` (and its `else if`s) takes a compile-time condition (L0218), and only the side it picks is checked and compiled, so that side may use what only some types have. A function returns on every path when the picked side does.

### 11.1 Reflection (`std.meta`)

```
fn inspect(comptime T: type, gui: *ui.Context, v: *T) {
    comptime for (i in 0..meta.field_count(T)) {
        comptime if (meta.kind(meta.field_type(T, i)) == .float && !meta.has_attr(T, i, "hidden")) {
            ui.slider(gui, meta.field_name(T, i), meta.field(v, i),
                      meta.attr(T, i, "range", 0, f32), meta.attr(T, i, "range", 1, f32));
        }
    }
}

struct Light { @range(0.0, 10.0) @label("Intensity") power: f32, @hidden id: u32, color: f32x3 }
pub const MODE_COUNT: u32 = meta.variant_count(Mode);
```

Generic code reads a type's shape at compile time. A field, variant or attribute argument is reached by a compile-time index (a `comptime for`'s variable, or a comptime parameter), so every query below is a constant, a type, or a string the compiler knows; an index out of range is L0205, and a type of the wrong kind L0200.

| Builtin | Gives |
|---|---|
| `meta.kind(T)` | a `meta.Kind`: `int`, `float`, `bool`, `vector`, `matrix`, `array`, `slice`, `pointer`, `struct_`, `packed_`, `enum_`, `union_`, `tuple`, `other` |
| `meta.type_name(T)` | its name as written (`"f32x3"`, `"[]const u8"`) |
| `meta.elem_type(T)`, `meta.count(T)` | a vector's, array's, slice's or pointer's element type (a matrix's column); a vector's components, an array's length, a matrix's columns |
| `meta.field_count(T)`, `field_name(T, i)`, `field_type(T, i)`, `field_offset(T, i)` | a struct's (also packed and resources) fields, or a tagged union's variants (a variant that carries nothing has the type `void`; packed fields have no byte offset) |
| `meta.field(p, i)` | a pointer to field `i` of the struct `*p`: `*field_type(T, i)`, `*const` when `p` is |
| `meta.has_attr(T, i, "name")`, `meta.attr(T, i, "name", k, R)` | whether field `i` has the attribute `@name`, and its argument `k` as an `R` (an integer, float, bool, enum or `[]const u8`): a compile-time constant computed where it is written; L0229 when the field has no such attribute |
| `meta.variant_count(E)`, `variant_name(E, i)`, `variant(E, i)` | an enum's members in order (a union's variants), and an enum's member `i` as a value |
| `meta.name_of(e)`, `meta.from_name(E, s)` | at run time: an enum value's name (`""` for a value with none), and `(E, bool)` for a name, through tables of the names in the program's constant data |

**Field attributes.** A struct field (or union variant) takes any attributes, `@name` or `@name(args...)`. Those that are not the stage attributes of §9.4 are metadata: the compiler only keeps them for `meta.has_attr` and `meta.attr`, whose arguments are compile-time constants. On a stage's inputs and outputs only the stage attributes are allowed (L0231), which catches a misspelled `@flat`.

---

## 12. C interop

```
extern "C" fn VirtualAlloc(addr: *u8, size: u64, kind: u32, protect: u32) -> *u8;
@export("lane_update") fn update(...) { ... }
```

- Structs, enums with a backing type, pointers and slices cross the boundary with the Win64 ABI: a slice is a 16-byte struct (pointer, `u64` length), so it is passed by reference to a copy, and returned through a hidden pointer.
- `@link("kernel32")` names the library a C function comes from: executables link `kernel32.lib` (found on the linker's path, or in `VULKAN_SDK\Lib`), and `lane run` loads `kernel32.dll`. An extern without `@link` must be one of the runtime's (L0702). `@link` takes one library name (L0032). C functions are not called at compile time.
- A call passes up to 20 arguments: the first four in registers, the rest on the stack (each frame has room for 16).
- For C's shapes: `*void`, `null`, `s.ptr`, NUL-terminated string literals (§2, §3.3), `type` aliases (§4), and field defaults and `..` in struct literals (§4.3).
- The standard library declares operations that need special checking (for example `cpu.dispatch`, which checks its arguments against a kernel) as body-less functions marked `@builtin("cpu.dispatch")`. Only names the compiler knows are accepted (L0030). Any other function without a body must be `extern` (L0031).
- **Callbacks.** `extern "C" fn name(...) -> R { body }` is a Lane function C can call: its value has the type `extern "C" fn(...) -> R`, for `RegisterClassExW`'s window procedure, a COM object's methods, `CreateThread`'s start routine or `qsort`'s comparison. Its parameters and result are integers (at most 64 bits), enums and pointers (L0200 for others), at most 10, in the Windows x64 convention; Lane code calls it as any `fn`. Each such function becomes one of 64 C entry points in the runtime, which runs it with Lane's context, on whatever thread C calls it from; a failure in it ends the program with its message. `lane run` does the same in the interpreter.
- **C function pointers.** An extern `fn` (`@link`) is a value of its `extern "C" fn(...)` type too (its address), and a value of such a type (from C: a COM vtable slot, `GetProcAddress`) is called like a function: `fp(x)`.
- C headers are never parsed by the compiler. Bindings are generated offline (`tools/vkgen` reads `vk.xml`; a libclang-based tool covers other headers) and checked into the repository.

---

## 13. Build

- The compiler is the build system. A project is the directory that contains `project.lane`, which is ordinary Lane code evaluated at compile time:
  ```
  import std.build;
  pub const project = build.Project{
      name = "particles",
      outputs = [
          build.exe("particles", "app"),
          build.spirv("kernels", "sim"),
      ],
      cpu_targets = [build.avx2, build.avx512],
  };
  ```
- `lane build [options] [dir]` finds `project.lane` in `dir` or the nearest directory above it. It then:
  - evaluates `project`;
  - checks the manifest: every output root is a module, output names are unique, an exe has CPU targets, and `gpu_lane_count` is a power of two from 4 to 64;
  - checks modules, reusing successful semantic checks keyed by source content and imported
    interfaces. Public function signatures and data declarations contribute to the interface.
    Generic code, globals and compile-time evaluation can require full implementation hashes;
  - lists kinds and names and exits for `--list-targets`. Otherwise `--target NAME` selects one output. `--startup` requires an executable and defaults to the last declared executable. With neither option all outputs are selected;
  - reuses selected outputs whose inputs and artifacts match their saved content hashes, unless given `--rebuild`;
  - writes changed `build.spirv` outputs to `lane-out/<name>/` (§9.1);
  - compiles changed `build.exe` outputs to `lane-out/<name>/<name>.exe`.

  `lane build` is the development build: Lane's own x86 backend, compiling for speed of building.
  `lane build --release` is the release build: the same program through LLVM (`-O3`), which needs
  LLVM's `clang` besides `lld-link`.
  Both produce the same outputs with the same behaviour, bit for bit; each output's build key
  includes the backend. `--opt` runs the x86 backend's own optimization passes; `--backend
  llvm|x86` is the switch underneath. (spec/llvm-backend.md, spec/x86-backend.md.)

  Manifest errors are L05xx.
- **Executables.** A `build.exe` output's module must have `pub fn main() -> i32` (its result is the exit code). `main` and every function and kernel it reaches compile to AVX2 code (by either backend) (lane count 8, so `cpu_targets` must include `build.avx2`) in a COFF object file, linked by `lld-link` with the CPU runtime (`runtime/cpu`).
  - The runtime checks for AVX2 at startup, runs `cpu.dispatch` on the pool's threads (one physical core each; the gangs of a workgroup that calls `group_barrier` run as fibers), and provides `std.mem`, `std.io` and `std.time`.
  - When kernels fail in several workgroups, the failure reported is the lowest workgroup's, as in `lane run`, however the threads were scheduled.
  - Debug info: each object carries CodeView (a symbol, a type and a line table per function, named `module.function`), and `lane-out/<name>/<name>.pdb` is linked next to the executable. Debuggers (Visual Studio, WinDbg, lldb) set breakpoints on Lane lines, step, show call stacks, and show locals and parameters:
    - where each local's current value lives over the code: a register (until the value's last use), or its frame slot;
    - a varying local shows as its 8 lanes (`n: u32[8]`; a vector as `x`, `y`, ... of 8 lanes each), a uniform one as itself, a local in memory (an array) with its type;
    - `lane build --debug` keeps named locals in slots for debuggers that cannot read CodeView ymm registers. It disables function inlining to preserve call sites and stack frames;
    - a local after its last use, or a uniform value assigned to a varying local, shows as not available.
    - A release build (`--release`) has functions, frames and lines (breakpoints, stepping, call stacks, the crash report) but no locals; functions LLVM inlined show as part of their callers.
  - A crash (a stack overflow from runaway recursion, or a fault) prints the Lane frames of the crashed thread with their lines, from the PDB, and exits with 101.
  - A module variable starts with the value its initializer has at build time: the compiler runs the initializer in the interpreter (L0703 if it cannot, or if the value holds a pointer known only at run time).
  - A failed bounds check, `expect` or `unreachable` prints the same message as `lane run` and exits with code 101.
  - `lane run <dir> [-- args]` runs `main` in the interpreter: an executable prints exactly what `lane run` prints, and `test.bat` checks this.
  - `std.fs` (whole files) and `std.os` (arguments, environment) behave the same in executables and `lane run` (one implementation, `runtime/cpu/lane_os.h`). They are not available at compile time (L0229): builds do not depend on the files or the environment around them.
  - C functions from DLLs (`@link`, §12) and Vulkan (`std.vk`, §9.2) work in executables and `lane run` alike.
  - Not in executables yet: the built-in textures (`gpu.texture2d` and the like; an output that uses them is skipped with warning L0705). Textures made with the GPU library (§9.3) work.
- **Libraries.** A `build.dll` output compiles the `@export pub fn` functions of its module, and everything they reach, as executables do, into `lane-out/<name>/<name>.dll` with its PDB. Each export keeps Lane's own calling convention, so its parameters and result can be any Lane types (structs, slices, vectors, pointers into the host's memory).
  - `@export` goes on a `pub fn` with Lane's convention, without arguments (L0032 otherwise). The export's name is the function's.
  - A library has its own copy of the runtime and its own module variables. It shares memory with the host (arenas, pointers), and a failed bounds check, `expect` or crash in it is reported as in the host, with the library's source lines.
  - A Lane program loads one with `std.lib`: `lib.open(path)`, `lib.symbol(F, &lib, name)` for an export as a function value of the type `F` the caller names (it must match the declaration; nothing checks it), `lib.close(&lib)`. Values that point into the library (its strings, function values) are invalid after `close`. A function type is a type argument like any other: `lib.symbol(fn (u32) -> u32, &l, "add")`.
  - Calls into a library work in executables. `lane run` loads libraries but refuses to call their exports.
  - Both backends export the same convention: a development host loads a release library and the other way round.
- Custom steps are `fn` code run by the interpreter.
- The cache is content-addressed. No timestamps and no globbing.
- `lane build` talks to a resident daemon, `lane serve`, which also serves the language server and pushes hot-reloaded kernels.
- **Multiple ISAs:** each kernel and `spmd fn` is compiled for every listed CPU target. The best variant is chosen once at load by CPUID, by patching a function table, so no call pays a dispatch cost.

---

## 14. Diagnostics and tooling

- Every diagnostic has a stable code (`L0201`), a primary span, and optional notes and fixes. `--json` emits machine-readable output.
- Code ranges: `L00xx` lexing and syntax, `L01xx` uniformity, `L02xx` types, widths and bits, `L03xx` memory access, `L04xx` allocation and effects.
- The syntax codes:

  | Code | Meaning |
  |---|---|
  | L0001 | unexpected character |
  | L0002 | block comment not terminated |
  | L0003 | string not terminated before the end of the line |
  | L0004 | malformed number literal |
  | L0005 | unknown escape sequence |
  | L0006 | character literal is empty, longer than one character, or not ASCII |
  | L0007 | f-string hole that is empty or not closed, or a lone `}` in an f-string's text (§5.5) |
  | L0010 | expected a specific token (a missing `;`, `)`, `{` and so on) |
  | L0011 | expected a declaration (often a statement outside a function) |
  | L0012 | expected an expression |
  | L0013 | expected a type |
  | L0014 | chained comparison |
  | L0015 | nesting deeper than 256 levels |
  | L0016 | unknown `extern` ABI |
  | L0017 | `spmd kernel` (`kernel` already implies `spmd`) |
  | L0018 | expected a name (for example, a keyword used as a name) |

- The checker's codes:

  | Code | Meaning |
  |---|---|
  | L0020 | unknown name |
  | L0022 | declared twice in one module, struct or enum |
  | L0023 | a local reuses a name already declared in the function (no shadowing) |
  | L0024 | imported module not found |
  | L0025 | import cycle |
  | L0026 | not a type |
  | L0027 | not callable (including calling a kernel directly) |
  | L0028 | wrong number of arguments |
  | L0029 | not `pub` in the imported module |
  | L0030 | unknown or malformed `@builtin` |
  | L0031 | function needs a body |
  | L0032 | malformed `@link`, or `@link` on something other than an `extern "C"` function |
  | L0101 | `spmd fn` parameter or return type without `uniform`/`varying` |
  | L0102 | varying value where a uniform one is required |
  | L0103 | uniform local or return under varying control flow |
  | L0104 | varying value, `foreach` or lane built-in outside SPMD code |
  | L0105 | `fn` code calls an `spmd fn` that has varying parameters or returns a varying value |
  | L0106 | kernel-only built-in (`global_id`, `group_barrier`, `group_shared`…) outside a kernel |
  | L0107 | `uniform`/`varying` nested inside a type |
  | L0200 | type mismatch |
  | L0201 | value or type does not fit (narrowing or sign change needs `trunc`/`sat`/`bitcast`) |
  | L0202 | bit range bound or width is not a compile-time constant |
  | L0203 | packed struct field widths do not add up to the backing width |
  | L0204 | mixed operand types |
  | L0205 | constant index or bit range out of range |
  | L0206 | operator not defined for the operand types |
  | L0207 | missing return |
  | L0208 | condition is not `bool` |
  | L0209 | conversion not allowed with `T(x)` |
  | L0210 | bad kernel attributes (`grid`, `group`) or kernel signature |
  | L0211 | assignment to a `let`, parameter or loop variable |
  | L0212 | no such field or swizzle |
  | L0213 | struct literal misses or repeats a field |
  | L0214 | not assignable, or `&` of a non-variable |
  | L0215 | `bitcast` between different widths |
  | L0216 | enum value does not fit its backing type |
  | L0217 | `concat` result wider than 64 bits |
  | L0218 | value must be a compile-time constant |
  | L0219 | declaration defined in terms of itself |
  | L0221 | `switch` on an enum or tagged union misses a value or variant and has no `default` |
  | L0222 | duplicate `case` value |
  | L0223 | `undefined` without a declared type |
  | L0224 | missing initializer |
  | L0225 | expression result unused |
  | L0226 | `break` in `foreach` |
  | L0227 | `break`/`continue` outside a loop, or leaving a `comptime for` |
  | L0228 | `static_assert` failed |
  | L0229 | compile-time evaluation failed (an `expect`, a bounds trap, a value that depends on `lane_count`) |
  | L0230 | compile-time evaluation ran out of fuel |
  | L0231 | a stage's inputs or outputs break the interface rules (§9.4) |
  | L0232 | a stage's built-in, `discard` or a derivative outside the stage it belongs to |
  | L0233 | `lane_count`, `foreach` or a lane-order cross-lane operation in a stage |
  | L0234 | `{ … }` or `.member` where no struct or enum type is expected: write the type (§4.3) |
  | L0235 | the enum has no such member (`E.member` or `.member`) |
  | L0236 | an f-string hole of a type with no formatter (§5.5) |
  | L0237 | a malformed f-string spec, or one that does not suit the hole's type |
  | L0238 | an f-string where no `@fmt` parameter takes it (a value, a plain parameter, a kernel or stage) |
  | L0239 | a malformed `@fmt` parameter (not `[]const u8`, two in one function, or a function that is not a sink) |
  | L0240 | a ray query used other than by the name of the `let` that starts it (§9.5) |
  | L0301 | arbitrary varying index into memory: use `gather`/`scatter` |
  | L0302 | recursion in SPMD code |
  | L0303 | write through `[]const` or `*const` |
  | L0601 | not supported by the SPIR-V backend yet |
  | L0602 | a kernel's workgroup x size is not a multiple of the GPU lane count |
  | L0701 | not supported by the native backend yet (x86, or LLVM with `--release`) |
  | L0702 | an extern function the CPU runtime does not provide |
  | L0703 | a module variable's initial value cannot be computed at build time |
  | L0704 | the object file could not be written or linked (`lld-link` missing, a link error) |
  | L0705 | warning: an exe output was skipped because it uses the `std.gpu` host API |
  | L0706 | `cpu.dispatch` of a kernel that traces rays (§9.5) |
  | L0501 | no `project.lane` found (`lane build`) |
  | L0502 | `project` is not a `pub const` of type `build.Project` |
  | L0503 | invalid manifest value (missing module, duplicate output name, lane count, no CPU targets) |

- Syntax errors are reported once per mistake. After an error the parser skips to the next `;`, the closing `}`, or a keyword that starts a statement or declaration. A repeated mistake inside one `{ … }` list is reported once.
- `lane check <dirs|files>` checks modules: each directory that holds `.lane` files is a module, and a single file is a module of its own. Diagnostics are printed in source order.
- `lane check --expect <files|dirs>` checks each file as a module of its own and compares its diagnostics with the codes listed in its `// expect: L0010 L0012` comments. A file with no such comment must produce no diagnostics. `--parse-only` stops after parsing. The compiler's own tests in `tests/parse` and `tests/check` use this.
- `lane check` only type-checks. `lane fmt` is the canonical formatter and has no options.
- `lane test <dirs>` runs every `test` block in the interpreter, once each at lane counts 4, 8, 16 and 64, so a test also shows its code does not depend on `lane_count`. `--lanes 8` picks one. `lane ir <dirs>` prints the IR (`spec/ir.md`). `lane eval <dir> <const>` prints a constant's value in Lane syntax.
- `lane test --gpu <dirs>` runs every `cpu.dispatch` in a test twice, from the same starting memory: once in the interpreter at the GPU's lane count, and once on the GPU through `runtime/gpu`.
  - Every buffer the arguments reach must come out the same, compared field by field. A mismatch names the kernel, the argument, the element, and both values.
  - It runs at every lane count the GPU supports (`--lanes` picks some).
  - Kernels that divide floats, or use `sqrt` or transcendental functions, are compared within a relative 1e-3.
  - A kernel that uses an atomic's old value, or exchanges or compare-and-swaps (§10.1), is compared buffer by buffer as a multiset: the same elements in any order. The summary counts these apart.
  - In this mode `std.mem` arenas allocate from the GPU heap, so slices have device addresses.
  - `lane gpu` shows the device it would use.
- `lane test --native <dirs>` does the same with native x86-64 code: each dispatch runs in the interpreter at lane count 8 and as AVX2 code compiled in process, from the same memory, and every buffer and texture must match bit for bit. Native f32 code flushes denormals like the interpreter (and f64 code does not). Operations the backend cannot compile yet are L0701. `--release` compiles each kernel as release builds do, through LLVM (clang's object, loaded in process); `--opt` with the x86 backend's optimization passes.
- A workgroup of several gangs that calls `group_barrier` runs its gangs as fibers on one thread, in the interpreter and in native code: at a barrier, every gang runs up to it before any continues.
- `lane explain <dir> [fn ...]` prints each `spmd fn` and kernel (or the functions named; `--all` adds `fn` code) with every source line annotated:
  - uniform (`U`) or varying (`V`) values;
  - IR operations: a static count, not cycles;
  - `m` when the line runs under a partial mask (varying control flow, or after some lanes returned);
  - memory accesses by pattern: scalar, contiguous, gather, scatter, and bounds checks;
  - cross-lane operations and calls;
  - what lowering did with control flow: a predicated `if`, a real branch on `any`, a loop that costs its slowest lane.

  `--json` gives the same data for tools. Machine instruction counts and spills come with the backends.
- `lane explain --expect <files>` checks `// explain: V contiguous-load !gather` comments, which state what explain must find on a line. The compiler's tests in `tests/explain` use this.
- `test "name" { ... }` and `bench "name" { ... }` blocks are built in. Tests use `expect(cond)`, which reports the expression and its operands when it fails. A benchmark pins its thread, uses `rdtsc`, and reports median, p99 and spread.

---

## 15. Open questions

- **Open:** error-handling convention, beyond enum codes and tuple returns.
- **Open:** methods or uniform call syntax (`p.step(dt)` for `step(p, dt)`). Currently there are free functions only.
- **Open:** whether `lane_count` can be doubled per target (x16 on AVX2) to hide latency, and how code selects that.
- **Open:** whether `f16` arithmetic on CPUs without AVX-512 FP16 is emulated or a compile error.

---

## Appendix A. Grammar

This EBNF matches `compiler/parse.c`. `{ x }` means zero or more, `[ x ]` means optional, and quoted text is a literal token. `step`, `grid`, `group` and `spirv` are ordinary identifiers that have meaning only in the positions shown.

```ebnf
file          = { decl } EOF ;
decl          = { attr } [ "pub" ] decl_body ;
decl_body     = import | const_decl | var_decl | fn_decl | extern_decl
              | struct_decl | packed_decl | resources_decl | enum_decl | union_decl | type_alias | test_decl ;
attr          = "@" IDENT [ "(" [ expr_list ] ")" ] ;

import        = "import" name_path [ "as" IDENT ] ";" ;
name_path     = IDENT { "." IDENT } ;
const_decl    = "const" IDENT [ ":" type ] "=" expr ";" ;
var_decl      = "var" IDENT [ ":" type ] [ "=" expr ] ";" ;

fn_decl       = [ "spmd" ] "fn" IDENT params [ "->" type ] block
              | "kernel" IDENT params [ "->" type ] { IDENT "(" [ expr_list ] ")" } block ;
extern_decl   = "extern" STRING [ "spmd" ] "fn" IDENT params [ "->" type ] ( ";" | block )   (* a body: a callback *)
              | "extern" "spirv" [ "spmd" ] "fn" IDENT params [ "->" type ]
                "=" IDENT [ "(" named_list ")" ] [ "[" named_list "]" ] ";" ;
params        = "(" [ param { "," param } [ "," ] ] ")" ;
param         = { attr } [ "comptime" ] IDENT ":" type ;
named_list    = IDENT ":" expr { "," IDENT ":" expr } [ "," ] ;

struct_decl   = "struct" IDENT fields ;
packed_decl   = "packed" "struct" IDENT ":" type fields ;
resources_decl= "resources" IDENT fields ;
fields        = "{" [ field { "," field } [ "," ] ] "}" ;
field         = { attr } IDENT ":" type [ "=" expr ] ;
type_alias    = "type" IDENT "=" type ";" ;
enum_decl     = "enum" IDENT ":" type "{" [ enum_value { "," enum_value } [ "," ] ] "}" ;
enum_value    = IDENT [ "=" expr ] ;
union_decl    = "union" IDENT [ ":" type ] "{" [ variant { "," variant } [ "," ] ] "}" ;   (* "union" here only *)
variant       = { attr } IDENT [ ":" type ] ;
test_decl     = ( "test" | "bench" ) STRING block ;

type          = ( "uniform" | "varying" ) type
              | "[" "]" [ "const" ] type
              | "[" expr "]" type
              | "*" [ "const" ] type
              | [ "extern" STRING ] "fn" "(" [ type { "," type } ] ")" [ "->" type ]
              | "(" type { "," type } ")"
              | "type"
              | name_path [ "<" type { "," type } ">" ] ;

block         = "{" { stmt } "}" ;
stmt          = { attr } stmt_body ;
stmt_body     = block
              | "let" IDENT [ ":" type ] "=" expr ";"
              | ( "let" | "var" ) "(" IDENT { "," IDENT } ")" "=" expr ";"
              | "var" IDENT [ ":" type ] [ "=" expr ] ";"
              | "group_shared" "var" IDENT ":" type ";"
              | const_decl
              | "if" "(" expr ")" block [ "else" ( if_stmt | block ) ]
              | "while" "(" expr ")" block
              | [ "comptime" ] "for" "(" IDENT "in" range [ "step" expr ] ")" block
              | "comptime" "if" "(" expr ")" block [ "else" ( if_stmt | block ) ]
              | "foreach" "(" IDENT "in" range { "," IDENT "in" range } ")" block
              | "switch" "(" expr ")" "{" { case } "}"
              | "return" [ expr ] ";"
              | "break" ";" | "continue" ";"
              | "defer" stmt
              | "fast" block
              | expr [ assign_op expr ] ";" ;
case          = ( "case" expr { "," expr } | "default" ) ":" block ;   (* on a union: .v or .v(name) *)
range         = expr ".." expr ;
assign_op     = "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" ;

expr          = binary ;                         (* precedence in §5.4 *)
binary        = unary { binary_op unary } ;
unary         = ( "-" | "!" | "~" | "&" ) unary | postfix ;
postfix       = primary { "(" [ expr_list ] ")"
                        | "[" index "]"
                        | "." IDENT
                        | "." "*"                           (* p.*: what p points to *)
                        | struct_body } ;                   (* struct_body only after a name_path *)
index         = expr | expr ".." [ expr ] | ".." [ expr ] | expr "+:" expr ;
field_init    = IDENT "=" expr ;
primary       = IDENT | INT | FLOAT | STRING | FSTRING | "true" | "false" | "undefined" | "null"
              | texture_type                       (* tex2d<T> and the like: a type argument *)
              | "(" expr ")" | "(" expr "," expr { "," expr } ")"
              | "[" [ expr_list ] "]"
              | struct_body                        (* { ... }: typed by context, §4.3 *)
              | "." IDENT ;                        (* .member: an enum value typed by context *)
struct_body   = "{" [ field_init { "," field_init } [ "," ] ] [ ".." ] "}" ;
expr_list     = expr { "," expr } [ "," ] ;
FSTRING       = 'f"' text { "{" expr [ ":" spec ] "}" text } '"' ;   (* lexed in pieces, §5.5 *)
```
