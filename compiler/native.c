// native.c: the x86-64 backend's shared state (NGen), the slot layout, and
// the C helpers native code calls. The code generator is native2.c
// (spec/x86-backend.md); native_gen.c drives it per function and module.
//
// A value is split into scalar leaves (a f32x3 has three, a slice two), and a
// varying value keeps each leaf's 8 lanes together: a varying i32 or f32 is
// exactly one ymm register. Leaves are 4 bytes per lane (8 for 64-bit
// integers, f64 and pointers); integers stay wrapped to their width, bools
// are 0 or -1. Arguments and results are passed in slot layout (leaf after
// leaf; a varying leaf's lanes together); a large uniform aggregate is passed
// by address and returned in memory layout (ng_big, native_mem.c).
//
// Native code runs in-process (`lane test --native`), where every dispatch is
// checked bit for bit against the interpreter.

enum { NL = LANE_CPU_LANES };   // lanes for AVX2

enum { LF_INT, LF_FLOAT, LF_BOOL };

typedef struct NLeaf {
    u8  kind;
    u8  sg;
    u8  size;       // bytes per lane in a slot: 4 or 8
    u8  mem_size;   // bytes in memory
    u16 bits;
    u32 mem_off;    // offset in memory layout
} NLeaf;

typedef struct NLeaves {
    NLeaf *l;
    u32    n;
    bool   ok;
} NLeaves;

// What native code and the dispatch loop share: runtime/cpu/lane_cpu.h.
typedef LaneCtx NativeCtx;
typedef LaneFn NativeFn;

#define CTX_OFF(field) ((i32)offsetof(NativeCtx, field))

// A symbol native code refers to by absolute address: a C function or a data
// block. The JIT uses `jit`; an object file gets a relocation to `name`.
typedef struct NSym {
    const char *name;
    const void *jit;
} NSym;

typedef struct NGen {
    Checker  *c;
    IrModule *m;
    Types    *t;
    Arena    *arena;
    X86       x;
    NLeaves  *leaf_cache;
    u32       leaf_cap;
    u32      *fn_labels;     // per IR function: label + 1
    u32      *queue, queue_count, queue_cap;   // functions to generate, in order
    bool      failed;
    // The function being generated.
    IrFunc   *f;
    u32       fi;
    u32       exit_label;
    u32       frame;
    u8      **global_table;  // per module variable: its address, filled before each dispatch
    u8       *global_used;   // per module variable: whether this kernel reaches it
    // Object files (lane build): absolute addresses become relocations.
    bool      obj;
    NSym     *syms;
    u32       sym_count, sym_cap;
    u32      *global_off;    // per module variable: offset in the globals block + 1
    u32       globals_size;
    char     *strings;       // failure messages ("file:line:col: ..."), NUL-terminated
    u32       strings_n, strings_cap;
    u32      *externs, extern_count, extern_cap;   // extern "C" functions called (ng_record_extern)
    bool      gpu_host;      // the program uses the std.gpu host API (not in the CPU runtime yet)
    u32       save_area;     // frame offset: callee-saved GPRs (7 x 8 bytes), then xmm6-15
    u32       used_gprs;     // bit per GPR the function uses
    u32       used_ymm;      // bit per ymm register the function uses (entries save xmm6-15 of them)
    u32       entry_fi;      // the function C code calls, besides kernels (main), or UINT32_MAX
    struct NFunc *funcs;     // every generated function, for unwind and debug data
    u32       func_count, func_cap;
    // Line numbers (debug info): where each source line's code starts.
    struct NLine *lines;
    u32       line_count, line_cap;
    u32       last_line;
    // Variables (debug info): each named local and its locations.
    struct NVar *vars;
    u32       var_count, var_cap;
    struct NLoc *locs;
    u32       loc_count, loc_cap;
    bool      debug_locals;  // lane build --debug: named locals' values also kept in their slots
    IrFunc  **inl;           // per function: its copy with small callees inlined (native_inline.c)
    u8       *inl_state;     // 0 not made, 1 being made, 2 made
    u8       *inl_rec;       // per function: part of a recursion (never inlined)
    u32      *inl_callers;   // per function: direct call sites across the module
    u32      *inl_stack, inl_depth;   // the functions being made, innermost last
    // A worker of the parallel code generator (native_par.c): it compiles one function at a time
    // into its own buffers; the functions it refers to get labels of its own (wl), and
    // diagnostics wait in pend until the merge reports them in the program's order.
    bool      worker;
    bool      par_retry;     // the function dispatches a kernel not lowered yet: compiled again later
    Arena    *keep;          // a worker's lasting allocations (the leaf cache); arena is reset after each function
    struct NParQueue *par;
    struct NWorkerLabel { u32 fi, label; } *wl;
    u32       wl_count, wl_cap;
    struct NDiag *pend;
    u32       pend_count, pend_cap;
} NGen;

// Appends to one of NGen's growing lists.
static void ng_push_u32(NGen *G, u32 **list, u32 *count, u32 *cap, u32 x) {
    if (*count == *cap) {
        u32 n = *cap ? *cap * 2 : 64;
        u32 *p = arena_array(G->arena, u32, n);
        if (*count) memcpy(p, *list, sizeof(u32) * *count);
        *list = p;
        *cap = n;
    }
    (*list)[(*count)++] = x;
}

// The program calls (or takes the address of) the extern "C" function sym.
static void ng_record_extern(NGen *G, u32 sym) {
    for (u32 k = 0; k < G->extern_count; k++) if (G->externs[k] == sym) return;
    ng_push_u32(G, &G->externs, &G->extern_count, &G->extern_cap, sym);
}

typedef struct NDiag {
    DiagSeverity sev;
    u16          code;
    u32          file, offset, length;
    char         msg[600];
} NDiag;

// A diagnostic from code generation: now, or (in a worker) when the merge reaches the function.
static void ng_diag(NGen *G, DiagSeverity sev, u16 code, u32 file, u32 offset, u32 length, const char *fmt, ...) {
    char msg[600];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof msg, fmt, args);
    va_end(args);
    if (!G->worker) { diag_emit(G->c->diags, sev, code, file, offset, length, "%s", msg); return; }
    if (G->pend_count == G->pend_cap) {
        u32 cap = G->pend_cap ? G->pend_cap * 2 : 8;
        NDiag *d = arena_array(G->arena, NDiag, cap);
        if (G->pend_count) memcpy(d, G->pend, sizeof(NDiag) * G->pend_count);
        G->pend = d;
        G->pend_cap = cap;
    }
    NDiag *d = &G->pend[G->pend_count++];
    d->sev = sev; d->code = code; d->file = file; d->offset = offset; d->length = length;
    snprintf(d->msg, sizeof d->msg, "%s", msg);
}

// A named local of a generated function and where it lives over its code.
typedef struct NVar {
    u32    func;             // index in NGen.funcs
    u32    decl;             // declaring node (in the function's unit)
    TypeId type;
    u8     varying, is_param, memory;   // memory: a resident local (memory layout), else slot layout
    u32    loc_first, loc_count;
} NVar;

enum { NLOC_RSP, NLOC_REG, NLOC_PIECE, NLOC_RSP_PIECE };
typedef struct NLoc {
    u32 start, end;          // code offsets
    u8  kind;                // NLOC_RSP: at [rsp + off]; NLOC_REG: in reg; NLOC_PIECE: bytes at off of the value in reg;
                             // NLOC_RSP_PIECE: bytes at parent of the value at [rsp + off]
    u8  reg;                 // GPR number, 16 + ymm number, or 32 + xmm number
    i32 off;
    u16 parent;
} NLoc;

typedef struct NLine {
    u32 offset;   // in the code
    u32 line;
} NLine;

// A generated function's layout, for its Windows x64 unwind data.
typedef struct NFunc {
    u32 start, prolog_end, end;   // code offsets
    u32 frame, save_area;
    u32 gprs, xmms;               // registers saved: bits by number
    u32 fi;                       // the IR function
    u32 line_first, line_count;   // its entries in NGen.lines
} NFunc;

// The source line of a node of the current function (1-based), through a
// table of line starts per unit (built when the unit changes).
static u32 ng_line_of(NGen *G, u32 node) {
    Unit *u = &G->c->modules[G->f->module]->units[G->f->unit];
    unit_line_starts(G->keep ? G->keep : G->arena, u);
    u32 line, col;
    unit_line_col(u, u->toks.offset[u->ast.token[node]], &line, &col);
    return line;
}

static void ng_add_line(NGen *G, u32 at, u32 line) {
    if (G->line_count == G->line_cap) {
        u32 cap = G->line_cap ? G->line_cap * 2 : 1024;
        NLine *l = arena_array(G->arena, NLine, cap);
        if (G->line_count) memcpy(l, G->lines, sizeof(NLine) * G->line_count);
        G->lines = l;
        G->line_cap = cap;
    }
    G->lines[G->line_count++] = (NLine){ at, line };
}

// Records that code from here on comes from `node`'s line.
static void ng_mark_line(NGen *G, u32 node) {
    if (!node || !G->obj) return;
    u32 line = ng_line_of(G, node);
    if (line == G->last_line) return;
    G->last_line = line;
    ng_add_line(G, G->x.n, line);
}

// The data blocks of an object file.
static const char NSYM_DATA[] = "__lane_data", NSYM_GLOBALS[] = "__lane_globals", NSYM_STRINGS[] = "__lane_strings";
// (A worker's reference to module variable `addend`, placed in __lane_globals by the merge.)
static const char NSYM_GLOBAL_REF[] = "__lane_global_ref";
// (A worker's reference to kernel `addend`'s SPIR-V, placed in __lane_data by the merge.)
static const char NSYM_SPIRV_REF[] = "__lane_spirv_ref";
// (Its length in words: the merge writes it into the code; not a relocation.)
static const char NSYM_SPIRV_COUNT[] = "__lane_spirv_count";

// The frame, from rsp: the callee home area (32 bytes) and stack arguments
// 5 to 20 of extern "C" calls (128), then the frame's own slots.
// Allocation's vector registers: ymm6-15 (xmm6-15 are callee-saved for C,
// so entry functions save the ones they use; ymm0-5 are scratch).
enum { NG_YMM0 = 6, NG_YMMS = 10 };

enum { F_OUT_ARGS = 16, F_ARGS = 32 + 8 * F_OUT_ARGS, F_RET = F_ARGS + 8, F_CTX = F_ARGS + 16, F_MASK = F_ARGS + 24,
       F_SCRATCH = F_ARGS + 32, SCRATCH_SIZE = 512 };

static void ng_fail(NGen *G, u32 node, const char *fmt, ...) {
    char msg[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof msg, fmt, args);
    va_end(args);
    if (G->f && node) {
        Unit *u = &G->c->modules[G->f->module]->units[G->f->unit];
        u32 tok = u->ast.token[node];
        ng_diag(G, DIAG_ERROR, 701, u->file, u->toks.offset[tok], u->toks.length[tok],
                "not supported by the x86 backend yet: %s", msg);
    } else {
        ng_diag(G, DIAG_ERROR, 701, 0, 0, 0, "not supported by the x86 backend yet: %s", msg);
    }
    G->failed = true;
}

static u32 ng_sym(NGen *G, const char *name, const void *jit) {
    for (u32 i = 0; i < G->sym_count; i++) if (strcmp(G->syms[i].name, name) == 0) return i;
    if (G->sym_count == G->sym_cap) {
        u32 cap = G->sym_cap ? G->sym_cap * 2 : 64;
        NSym *s = arena_array(G->arena, NSym, cap);
        if (G->sym_count) memcpy(s, G->syms, sizeof(NSym) * G->sym_count);
        G->syms = s;
        G->sym_cap = cap;
    }
    G->syms[G->sym_count] = (NSym){ name, jit };
    return G->sym_count++;
}

// r = the address of symbol + addend.
static void ng_addr(NGen *G, int r, u32 sym, i64 addend) {
    if (G->obj) x_mov_imm64_sym(&G->x, r, sym, addend);
    else x_mov_imm64(&G->x, r, (u64)(uintptr_t)G->syms[sym].jit + (u64)addend);
}

// Adds "file:line:col: what" to the strings block; returns its offset.
static u32 ng_where(NGen *G, u32 node, const char *what) {
    char buf[1024];
    u32 n = 0;
    if (G->f && node) {
        Unit *u = &G->c->modules[G->f->module]->units[G->f->unit];
        u32 tok = u->ast.token[node], line, col;
        unit_line_starts(G->keep ? G->keep : G->arena, u);
        unit_line_col(u, u->toks.offset[tok], &line, &col);
        char path[600];
        u32 pn = 0;
        for (const char *c = u->path; *c && pn + 2 < sizeof path; c++) {   // the message is a printf format
            if (*c == '%') path[pn++] = '%';
            path[pn++] = *c;
        }
        path[pn] = 0;
        n = (u32)snprintf(buf, sizeof buf, "%s:%u:%u: %s", path, line, col, what);
    } else {
        n = (u32)snprintf(buf, sizeof buf, "%s", what);
    }
    if (n >= sizeof buf) n = sizeof buf - 1;
    if (G->strings_n + n + 1 > G->strings_cap) {
        u32 cap = (G->strings_cap + n + 1) * 2;
        char *s = arena_array(G->arena, char, cap);
        if (G->strings_n) memcpy(s, G->strings, G->strings_n);
        G->strings = s;
        G->strings_cap = cap;
    }
    u32 at = G->strings_n;
    memcpy(G->strings + at, buf, n + 1);
    G->strings_n += n + 1;
    return at;
}

// ---------------------------------------------------------------------------
// Leaves

static bool leaves_into(NGen *G, TypeId id, NLeaf *out, u32 *n, u32 cap, u32 base) {
    Types *t = G->t;
    const Type ty = *type_get(t, id);
    switch ((TypeKind)ty.kind) {
    case TY_BOOL:
        if (*n == cap) return false;
        out[(*n)++] = (NLeaf){ LF_BOOL, 0, 4, 1, 1, base };
        return true;
    case TY_INT: case TY_ENUM: case TY_PACKED: case TY_PTR: case TY_FNPTR: case TY_TEXTURE: case TY_SAMPLER:
    case TY_ACCEL: {
        u32 bits = 64;
        bool sg = false;
        if (ty.kind == TY_INT) { bits = ty.bits; sg = (ty.flags & TF_SIGNED) != 0; }
        if (ty.kind == TY_ENUM || ty.kind == TY_PACKED) {
            const Type *b = type_get(t, G->c->syms[ty.decl]->backing);
            bits = b->bits;
            sg = (b->flags & TF_SIGNED) != 0;
        }
        if (ty.kind == TY_TEXTURE || ty.kind == TY_SAMPLER) bits = 32;
        u32 ms = bits <= 8 ? 1 : bits <= 16 ? 2 : bits <= 32 ? 4 : 8;
        if (*n == cap) return false;
        out[(*n)++] = (NLeaf){ LF_INT, sg, (u8)(bits > 32 ? 8 : 4), (u8)ms, (u16)bits, base };
        return true;
    }
    case TY_FLOAT:
        if (ty.bits == 16) return false;
        if (*n == cap) return false;
        out[(*n)++] = (NLeaf){ LF_FLOAT, 1, (u8)(ty.bits / 8), (u8)(ty.bits / 8), ty.bits, base };
        return true;
    case TY_VECTOR: case TY_MATRIX: {
        u32 count = ty.kind == TY_VECTOR ? (u32)ty.count : (u32)ty.count * ty.bits;
        u64 es = type_size(G->c, ty.elem);
        for (u32 i = 0; i < count; i++) if (!leaves_into(G, ty.elem, out, n, cap, base + (u32)(es * i))) return false;
        return true;
    }
    case TY_ARRAY: {
        u64 es = type_size(G->c, ty.elem);
        for (u64 i = 0; i < ty.count; i++) if (!leaves_into(G, ty.elem, out, n, cap, base + (u32)(es * i))) return false;
        return true;
    }
    case TY_SLICE:
        if (*n + 2 > cap) return false;
        out[(*n)++] = (NLeaf){ LF_INT, 0, 8, 8, 64, base };
        out[(*n)++] = (NLeaf){ LF_INT, 0, 8, 8, 64, base + 8 };
        return true;
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = G->c->syms[ty.decl];
        type_size(G->c, id);
        for (u32 i = 0; i < s->field_count; i++) {
            if (!leaves_into(G, s->fields[i].type, out, n, cap, base + (u32)s->fields[i].offset)) return false;
        }
        return true;
    }
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(t, id); i++) {
            if (!leaves_into(G, type_tuple_elem(t, id, i), out, n, cap, base + (u32)tuple_offset(G->c, id, i))) return false;
        }
        return true;
    case TY_UNION:   // its storage words (union_storage): the tag and payload are read through memory
        return leaves_into(G, union_storage(G->c, id), out, n, cap, base);
    default:
        return false;
    }
}

static NLeaves *leaves(NGen *G, TypeId id) {
    if (id >= G->leaf_cap) {
        u32 cap = G->t->count + 256;
        NLeaves *c = arena_array(G->keep ? G->keep : G->arena, NLeaves, cap);
        if (G->leaf_cap) memcpy(c, G->leaf_cache, sizeof(NLeaves) * G->leaf_cap);
        G->leaf_cache = c;
        G->leaf_cap = cap;
    }
    NLeaves *e = &G->leaf_cache[id];
    if (e->l || e->n || e->ok) return e;
    NLeaf tmp[4096];
    u32 n = 0;
    e->ok = id != G->t->t_void && leaves_into(G, id, tmp, &n, ARRAY_COUNT(tmp), 0);
    e->l = arena_array(G->keep ? G->keep : G->arena, NLeaf, n + 1);
    memcpy(e->l, tmp, sizeof(NLeaf) * n);
    e->n = n;
    if (!e->ok) e->n = 0;
    return e;
}

static u32 slot_size(NGen *G, TypeId t, bool varying) {
    NLeaves *ls = leaves(G, t);
    u32 s = 0;
    for (u32 i = 0; i < ls->n; i++) s += ls->l[i].size * (varying ? NL : 1);
    return s;
}

// Uniform structs, tuples, arrays and unions of more than this many bytes are not split into
// leaves: they are held in memory (native_mem.c), passed by address and returned in memory layout.
enum { NG_BIG_BYTES = 64 };

static bool ng_big(NGen *G, TypeId t) {
    if (!t || t == G->t->t_void) return false;
    switch (type_kind(G->t, t)) {
    case TY_STRUCT: case TY_RESOURCES: case TY_TUPLE: case TY_ARRAY: case TY_UNION: return type_size(G->c, t) > NG_BIG_BYTES;
    default: return false;
    }
}

// An argument's bytes in the argument block: its slots, or a large uniform one's address.
static u32 arg_size(NGen *G, TypeId t, bool varying) { return !varying && ng_big(G, t) ? 8 : slot_size(G, t, varying); }

static u32 leaf_offset(NGen *G, TypeId t, u32 li, bool varying) {
    NLeaves *ls = leaves(G, t);
    u32 s = 0;
    for (u32 i = 0; i < li && i < ls->n; i++) s += ls->l[i].size * (varying ? NL : 1);
    return s;
}

// ---------------------------------------------------------------------------
// Failures

static void ctx_reg(NGen *G, int r) { x_mov_load64(&G->x, r, xm(RSP, F_CTX)); }

// The message an executable prints for a failure (bounds, expect, unreachable) at
// `node`, as the interpreter words it: a printf format the runtime fills with the
// index, the length and the lane (runtime/cpu/lane_cpu.c). Returns its offset in
// the strings block.
static u32 ng_fail_message(NGen *G, u32 kind, u32 node) {
    bool spmd = G->f->kind != FK_FN;
    char what[600];
    u32 at_node = node;
    if (kind == LANE_FAIL_BOUNDS) {
        snprintf(what, sizeof what, "index %%llu is out of range for length %%llu%s", spmd ? " (lane %u)" : "");
    } else if (kind == LANE_FAIL_EXPECT) {
        Unit *u = &G->c->modules[G->f->module]->units[G->f->unit];
        Ast *ast = &u->ast;
        at_node = ast->a[node];
        u32 t0 = ast->token[at_node], t = t0, depth = 0;   // the call's text, as the interpreter reports it
        for (; t < u->toks.count; t++) {
            if (u->toks.kind[t] == TOK_LPAREN) depth++;
            if (u->toks.kind[t] == TOK_RPAREN && --depth == 0) break;
        }
        if (t >= u->toks.count) t = t0;
        u32 start = u->toks.offset[t0];
        u32 len = u->toks.offset[t] + u->toks.length[t] - start;
        if (len > 400) len = 400;
        u32 n = 0;
        for (u32 i = 0; i < len; i++) {   // '%' in the source must print as itself
            if (u->text.ptr[start + i] == '%') what[n++] = '%';
            what[n++] = u->text.ptr[start + i];
        }
        snprintf(what + n, sizeof what - n, " failed%s", spmd ? " in lane %u" : "");
    } else {
        snprintf(what, sizeof what, "reached code that should be unreachable");
    }
    return ng_where(G, at_node, what);
}

// Records a failure in the context and leaves the function.
static void fail_exit(NGen *G, u32 kind, u32 node, u32 lane) {
    if (G->obj) {
        u32 at = ng_fail_message(G, kind, node);
        ng_addr(G, RAX, ng_sym(G, NSYM_STRINGS, NULL), at);
        ctx_reg(G, R11);
        x_mov_store64(&G->x, xm(R11, CTX_OFF(fail_where)), RAX);
    }
    ctx_reg(G, R11);
    x_mov_imm64(&G->x, RAX, kind);
    x_mov_store32(&G->x, xm(R11, CTX_OFF(failed)), RAX);
    x_mov_imm64(&G->x, RAX, G->fi);
    x_mov_store32(&G->x, xm(R11, CTX_OFF(fail_fn)), RAX);
    x_mov_imm64(&G->x, RAX, node);
    x_mov_store32(&G->x, xm(R11, CTX_OFF(fail_node)), RAX);
    x_mov_imm64(&G->x, RAX, lane);
    x_mov_store32(&G->x, xm(R11, CTX_OFF(fail_lane)), RAX);
    x_jmp(&G->x, G->exit_label);
}

// ---------------------------------------------------------------------------
// Helpers in C, called from native code. Each matches the interpreter.

// The helpers shared with the CPU runtime are in runtime/cpu/lane_cpu_helpers.h.

// Textures: the interpreter's table, so native code and the interpreter read
// and write the same texels (coordinates: i64[3]; texels: memory layout).
static Interp *g_native_interp;   // for type information while native code runs

static void nh_tex_load(u32 index, const i64 *p, u8 *out) {
    if (index >= g_texture_count) { memset(out, 0, 16); return; }
    LaneTexture *t = &g_textures[index];
    u8 *texel = texel_at(t, p);
    if (texel) memcpy(out, texel, t->texel_size); else memset(out, 0, t->texel_size);
}

static void nh_tex_store(u32 index, const i64 *p, const u8 *texel_in) {
    if (index >= g_texture_count) return;
    LaneTexture *t = &g_textures[index];
    u8 *texel = texel_at(t, p);
    if (texel) memcpy(texel, texel_in, t->texel_size);
}

static void nh_tex_sample(u32 index, u32 sampler, const float *uv, u8 *out) {
    if (index >= g_texture_count || sampler >= g_sampler_count) { memset(out, 0, 16); return; }
    double u[3] = { uv[0], uv[1], uv[2] };
    NH_DEFAULT_CSR(sample_texture(g_native_interp, &g_textures[index], &g_samplers[sampler], u, out));
}

// sample_cmp_lod, gather4 and gather4_cmp: in[0..2] the coordinates, in[3] the
// reference (an f32) or gather4's component (a u32), in[4] (a u32) the builtin.
static void nh_tex_sample_ext(u32 index, u32 sampler, const float *in, u8 *out) {
    if (index >= g_texture_count || sampler >= g_sampler_count) { memset(out, 0, 16); return; }
    double u[3] = { in[0], in[1], in[2] };
    u32 comp, b;
    memcpy(&comp, in + 3, 4);
    memcpy(&b, in + 4, 4);
    LaneTexture *t = &g_textures[index];
    LaneSampler *s = &g_samplers[sampler];
    if (b == B_SAMPLE_CMP_LOD) {
        float r;
        NH_DEFAULT_CSR(r = sample_compare(t, s, u, in[3]));
        memcpy(out, &r, 4);
    } else {
        NH_DEFAULT_CSR(gather_texture(t, s, u, comp, b == B_GATHER4_CMP, in[3], out));
    }
}

// std.cpu's atomics, as the runtime has them (runtime/cpu/lane_cpu.c): what kernels run by the test runner call.
static u32 lane_atomic_load_32(u32 *p, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_LOAD, 4, p, 0, 0, o); }
static u64 lane_atomic_load_64(u64 *p, u32 o) { return lane_os_atomic(LANE_ATOMIC_LOAD, 8, p, 0, 0, o); }
static void lane_atomic_store_32(u32 *p, u32 v, u32 o) { lane_os_atomic(LANE_ATOMIC_STORE, 4, p, v, 0, o); }
static void lane_atomic_store_64(u64 *p, u64 v, u32 o) { lane_os_atomic(LANE_ATOMIC_STORE, 8, p, v, 0, o); }
static u32 lane_atomic_add_32(u32 *p, u32 v, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_ADD, 4, p, v, 0, o); }
static u64 lane_atomic_add_64(u64 *p, u64 v, u32 o) { return lane_os_atomic(LANE_ATOMIC_ADD, 8, p, v, 0, o); }
static u32 lane_atomic_exchange_32(u32 *p, u32 v, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_EXCHANGE, 4, p, v, 0, o); }
static u64 lane_atomic_exchange_64(u64 *p, u64 v, u32 o) { return lane_os_atomic(LANE_ATOMIC_EXCHANGE, 8, p, v, 0, o); }
static u32 lane_atomic_cas_32(u32 *p, u32 e, u32 d, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_CAS, 4, p, e, d, o); }
static u64 lane_atomic_cas_64(u64 *p, u64 e, u64 d, u32 o) { return lane_os_atomic(LANE_ATOMIC_CAS, 8, p, e, d, o); }

// Every C function native code calls, by name: in an executable the runtime
// defines each (runtime/cpu), in the JIT the compiler's own copy is called.
static const struct { const char *name; const void *fn; } nh_table[] = {
    { "nh_sinf", (const void *)nh_sinf }, { "nh_cosf", (const void *)nh_cosf }, { "nh_tanf", (const void *)nh_tanf },
    { "nh_tan", (const void *)nh_tan }, { "nh_expf", (const void *)nh_expf },
    { "nh_logf", (const void *)nh_logf }, { "nh_powf", (const void *)nh_powf }, { "nh_atan2f", (const void *)nh_atan2f },
    { "nh_atan2", (const void *)nh_atan2 }, { "nh_fmaf", (const void *)nh_fmaf },
    { "nh_fmodf", (const void *)nh_fmodf }, { "nh_u64_to_f32", (const void *)nh_u64_to_f32 },
    { "nh_i64_to_f32", (const void *)nh_i64_to_f32 }, { "nh_sin", (const void *)nh_sin }, { "nh_cos", (const void *)nh_cos },
    { "nh_exp", (const void *)nh_exp }, { "nh_log", (const void *)nh_log }, { "nh_pow", (const void *)nh_pow },
    { "nh_fma", (const void *)nh_fma }, { "nh_fmod", (const void *)nh_fmod }, { "nh_u64_to_f64", (const void *)nh_u64_to_f64 },
    { "nh_f2i", (const void *)nh_f2i }, { "nh_bitop", (const void *)nh_bitop },
    { "nh_tex_load", (const void *)nh_tex_load }, { "nh_tex_store", (const void *)nh_tex_store },
    { "nh_tex_sample", (const void *)nh_tex_sample },
    { "nh_tex_sample_ext", (const void *)nh_tex_sample_ext }, { "lane_gang_yield", (const void *)gang_yield },
    { "lane_atomic_load_32", (const void *)lane_atomic_load_32 }, { "lane_atomic_load_64", (const void *)lane_atomic_load_64 },
    { "lane_atomic_store_32", (const void *)lane_atomic_store_32 }, { "lane_atomic_store_64", (const void *)lane_atomic_store_64 },
    { "lane_atomic_add_32", (const void *)lane_atomic_add_32 }, { "lane_atomic_add_64", (const void *)lane_atomic_add_64 },
    { "lane_atomic_exchange_32", (const void *)lane_atomic_exchange_32 }, { "lane_atomic_exchange_64", (const void *)lane_atomic_exchange_64 },
    { "lane_atomic_cas_32", (const void *)lane_atomic_cas_32 }, { "lane_atomic_cas_64", (const void *)lane_atomic_cas_64 },
};

// The compiler's own copy of the C function called name, for JIT code; NULL: it has none.
static const void *nh_find(const char *name) {
    for (u32 i = 0; i < ARRAY_COUNT(nh_table); i++) if (!strcmp(nh_table[i].name, name)) return nh_table[i].fn;
    return NULL;
}

static void call_c(NGen *G, const void *fn) {
    const char *name = NULL;
    for (u32 i = 0; i < ARRAY_COUNT(nh_table); i++) if (nh_table[i].fn == fn) name = nh_table[i].name;
    if (!name) { ng_fail(G, 0, "internal: a helper with no name"); return; }
    ng_addr(G, RAX, ng_sym(G, name, fn), 0);
    x_vzeroupper(&G->x);   // C code runs legacy SSE; no ymm value lives across a call
    x_call_reg(&G->x, RAX);
}

