// native.c: the x86-64 backend, first slice: AVX2, lane_count 8.
//
// Every IR value has a slot in the function's frame. A value is split into
// scalar leaves (a f32x3 has three, a slice two), and a varying value keeps
// each leaf's 8 lanes together: a varying i32 or f32 is exactly one ymm
// register. Leaves are 4 bytes per lane (8 for 64-bit integers, f64 and
// pointers); integers stay wrapped to their width, bools are 0 or -1.
//
// 32-bit arithmetic, comparisons and selects on varying values compile to
// AVX2 instructions; everything else compiles to straight-line per-lane
// code. There is no register allocation yet: each instruction loads its
// operands from their slots and stores its result.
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
    u32       queue[256], queue_count;
    bool      failed;
    // The function being generated.
    IrFunc   *f;
    u32       fi;
    u32      *voff;          // per value: frame offset of its slot
    u32      *alloca_mem;    // per ALLOCA: frame offset of its memory
    u32      *block_labels;
    u32       exit_label;
    u32       frame;
    u32       scratch, phi_stage, call_area;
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
    u32       externs[256], extern_count;   // extern "C" functions called
    bool      gpu_host;      // the program uses the std.gpu host API (not in the CPU runtime yet)
} NGen;

// The data blocks of an object file.
static const char NSYM_DATA[] = "__lane_data", NSYM_GLOBALS[] = "__lane_globals", NSYM_STRINGS[] = "__lane_strings";

enum { F_ARGS = 32, F_RET = 40, F_CTX = 48, F_MASK = 56, F_SCRATCH = 64, SCRATCH_SIZE = 512 };

static void ng_fail(NGen *G, u32 node, const char *fmt, ...) {
    char msg[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof msg, fmt, args);
    va_end(args);
    if (G->f && node) {
        Unit *u = &G->c->modules[G->f->module]->units[G->f->unit];
        u32 tok = u->ast.token[node];
        diag_emit(G->c->diags, DIAG_ERROR, 701, u->file, u->toks.offset[tok], u->toks.length[tok],
                  "not supported by the x86 backend yet: %s", msg);
    } else {
        diag_emit(G->c->diags, DIAG_ERROR, 701, 0, 0, 0, "not supported by the x86 backend yet: %s", msg);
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
        offset_to_line_col(u->text, u->toks.offset[tok], &line, &col);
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
    case TY_INT: case TY_ENUM: case TY_PACKED: case TY_PTR: case TY_TEXTURE: case TY_SAMPLER: {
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
    default:
        return false;
    }
}

static NLeaves *leaves(NGen *G, TypeId id) {
    if (id >= G->leaf_cap) {
        u32 cap = G->t->count + 256;
        NLeaves *c = arena_array(G->arena, NLeaves, cap);
        if (G->leaf_cap) memcpy(c, G->leaf_cache, sizeof(NLeaves) * G->leaf_cap);
        G->leaf_cache = c;
        G->leaf_cap = cap;
    }
    NLeaves *e = &G->leaf_cache[id];
    if (e->l || e->n || e->ok) return e;
    NLeaf tmp[256];
    u32 n = 0;
    e->ok = id != G->t->t_void && leaves_into(G, id, tmp, &n, ARRAY_COUNT(tmp), 0);
    e->l = arena_array(G->arena, NLeaf, n + 1);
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

static u32 leaf_offset(NGen *G, TypeId t, u32 li, bool varying) {
    NLeaves *ls = leaves(G, t);
    u32 s = 0;
    for (u32 i = 0; i < li && i < ls->n; i++) s += ls->l[i].size * (varying ? NL : 1);
    return s;
}

static bool vy(NGen *G, IrValue v) { return G->f->insts[v].varying; }
static TypeId vt_(NGen *G, IrValue v) { return G->f->insts[v].type; }

// The frame address of lane k of leaf li of value v (uniform values: lane 0).
static XMem S(NGen *G, IrValue v, u32 li, u32 k) {
    bool var = vy(G, v);
    NLeaves *ls = leaves(G, vt_(G, v));
    u32 size = li < ls->n ? ls->l[li].size : 4;
    return xm(RSP, (i32)(G->voff[v] + leaf_offset(G, vt_(G, v), li, var) + (var ? k * size : 0)));
}

static NLeaf *L_(NGen *G, IrValue v, u32 li) { return &leaves(G, vt_(G, v))->l[li]; }
static u32 nleaves(NGen *G, IrValue v) { return leaves(G, vt_(G, v))->n; }
static u32 lanes_of_v(NGen *G, IrValue v) { return vy(G, v) ? NL : 1; }

// Integer lane into a 64-bit register, sign- or zero-extended.
static void ld_int(NGen *G, int r, IrValue v, u32 li, u32 k) {
    NLeaf *l = L_(G, v, li);
    XMem m = S(G, v, li, k);
    if (l->size == 8) x_mov_load64(&G->x, r, m);
    else if (l->sg || l->kind == LF_BOOL) x_movsxd_load(&G->x, r, m);
    else x_mov_load32(&G->x, r, m);
}

// Wraps a 64-bit register to a leaf's width.
static void norm_reg(NGen *G, int r, NLeaf *l) {
    if (l->kind != LF_INT || l->bits >= 64) return;
    x_shift_imm(&G->x, SH_SHL, r, (u8)(64 - l->bits));
    x_shift_imm(&G->x, l->sg ? SH_SAR : SH_SHR, r, (u8)(64 - l->bits));
}

static void st_int(NGen *G, IrValue v, u32 li, u32 k, int r) {
    NLeaf *l = L_(G, v, li);
    norm_reg(G, r, l);
    if (l->size == 8) x_mov_store64(&G->x, S(G, v, li, k), r);
    else x_mov_store32(&G->x, S(G, v, li, k), r);
}

static void ld_f(NGen *G, int xr, IrValue v, u32 li, u32 k) {
    if (L_(G, v, li)->bits == 64) x_movsd_load(&G->x, xr, S(G, v, li, k));
    else x_movss_load(&G->x, xr, S(G, v, li, k));
}

static void st_f(NGen *G, IrValue v, u32 li, u32 k, int xr) {
    if (L_(G, v, li)->bits == 64) x_movsd_store(&G->x, S(G, v, li, k), xr);
    else x_movss_store(&G->x, S(G, v, li, k), xr);
}

// Raw lane copy (any leaf kind).
static void copy_lane_raw(NGen *G, XMem dst, XMem src, u32 size) {
    if (size == 8) { x_mov_load64(&G->x, RAX, src); x_mov_store64(&G->x, dst, RAX); }
    else { x_mov_load32(&G->x, RAX, src); x_mov_store32(&G->x, dst, RAX); }
}

// Copies leaf sl of value src to leaf dl of value dst, broadcasting a
// uniform source into a varying destination.
static void copy_leaf(NGen *G, IrValue dst, u32 dl, IrValue src, u32 sl) {
    u32 size = L_(G, dst, dl)->size;
    for (u32 k = 0; k < lanes_of_v(G, dst); k++) copy_lane_raw(G, S(G, dst, dl, k), S(G, src, sl, vy(G, src) ? k : 0), size);
}

// A whole value between frame offsets (or base registers), broadcasting when
// a uniform value goes into a varying layout.
static void copy_layout(NGen *G, TypeId t, int dbase, i32 doff, bool dvar, int sbase, i32 soff, bool svar) {
    NLeaves *ls = leaves(G, t);
    u32 da = 0, sa = 0;
    for (u32 i = 0; i < ls->n; i++) {
        u32 size = ls->l[i].size;
        for (u32 k = 0; k < (dvar ? NL : 1u); k++) {
            copy_lane_raw(G, xm(dbase, doff + (i32)(da + k * size)), xm(sbase, soff + (i32)(sa + (svar ? k : 0) * size)), size);
        }
        da += size * (dvar ? NL : 1);
        sa += size * (svar ? NL : 1);
    }
}

// Skips the rest when lane k of `mask` is off. Returns the label to place.
static u32 lane_guard(NGen *G, IrValue mask, u32 k) {
    if (!mask) return UINT32_MAX;
    u32 skip = x_label(&G->x);
    x_cmp_mem32_imm(&G->x, S(G, mask, 0, vy(G, mask) ? k : 0), 0);
    x_jcc(&G->x, CC_E, skip);
    return skip;
}

static void lane_guard_end(NGen *G, u32 label) { if (label != UINT32_MAX) x_place(&G->x, label); }

// Jumps to `skip` when no lane of `mask` is on.
static u32 any_guard(NGen *G, IrValue mask) {
    if (!mask) return UINT32_MAX;
    u32 skip = x_label(&G->x);
    x_alu_rr(&G->x, ALU_XOR, RAX, RAX);
    for (u32 k = 0; k < lanes_of_v(G, mask); k++) {
        x_mov_load32(&G->x, RCX, S(G, mask, 0, k));
        x_alu_rr(&G->x, ALU_OR, RAX, RCX);
    }
    x_test_rr(&G->x, RAX, RAX);
    x_jcc(&G->x, CC_E, skip);
    return skip;
}

static void ctx_reg(NGen *G, int r) { x_mov_load64(&G->x, r, xm(RSP, F_CTX)); }

// Records a failure in the context and leaves the function.
static void fail_exit(NGen *G, u32 kind, u32 node, u32 lane) {
    if (G->obj) {
        // The interpreter's message, as a printf format the runtime fills
        // with the index, the length and the lane (runtime/cpu/lane_cpu.c).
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
        u32 at = ng_where(G, at_node, what);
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

// Under DAZ, multiplying by 1.0 flushes a denormal to zero; under FTZ it
// flushes a denormal result. Used where values pass through C.
static void flush_xmm(NGen *G, int xr, bool dbl) {
    x_mov_imm64(&G->x, RAX, dbl ? 0x3FF0000000000000ull : 0x3F800000u);
    x_movq_x_r(&G->x, 7, RAX);
    x_fop(&G->x, dbl, 0x59, xr, 7);
}

// f64 code runs with the default MXCSR: the interpreter flushes only f32.
static void csr_set(NGen *G, bool ftz) {
    ctx_reg(G, R11);
    x_ldmxcsr(&G->x, xm(R11, ftz ? CTX_OFF(csr_ftz) : CTX_OFF(csr_default)));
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

// Every C function native code calls, by name: in an executable the runtime
// defines each (runtime/cpu), in the JIT the compiler's own copy is called.
static const struct { const char *name; const void *fn; } nh_table[] = {
    { "nh_sinf", (const void *)nh_sinf }, { "nh_cosf", (const void *)nh_cosf }, { "nh_expf", (const void *)nh_expf },
    { "nh_logf", (const void *)nh_logf }, { "nh_powf", (const void *)nh_powf }, { "nh_fmaf", (const void *)nh_fmaf },
    { "nh_fmodf", (const void *)nh_fmodf }, { "nh_u64_to_f32", (const void *)nh_u64_to_f32 },
    { "nh_i64_to_f32", (const void *)nh_i64_to_f32 }, { "nh_sin", (const void *)nh_sin }, { "nh_cos", (const void *)nh_cos },
    { "nh_exp", (const void *)nh_exp }, { "nh_log", (const void *)nh_log }, { "nh_pow", (const void *)nh_pow },
    { "nh_fma", (const void *)nh_fma }, { "nh_fmod", (const void *)nh_fmod }, { "nh_u64_to_f64", (const void *)nh_u64_to_f64 },
    { "nh_f2i", (const void *)nh_f2i }, { "nh_bitop", (const void *)nh_bitop },
    { "nh_tex_load", (const void *)nh_tex_load }, { "nh_tex_store", (const void *)nh_tex_store },
    { "nh_tex_sample", (const void *)nh_tex_sample }, { "lane_gang_yield", (const void *)gang_yield },
};

static void call_c(NGen *G, const void *fn) {
    const char *name = NULL;
    for (u32 i = 0; i < ARRAY_COUNT(nh_table); i++) if (nh_table[i].fn == fn) name = nh_table[i].name;
    if (!name) { ng_fail(G, 0, "internal: a helper with no name"); return; }
    ng_addr(G, RAX, ng_sym(G, name, fn), 0);
    x_call_reg(&G->x, RAX);
}

// ---------------------------------------------------------------------------
// Vector (AVX2) paths: a varying value whose leaves are all 4 bytes.

static bool all_leaves4(NGen *G, IrValue v) {
    NLeaves *ls = leaves(G, vt_(G, v));
    if (!ls->ok || !ls->n) return false;
    for (u32 i = 0; i < ls->n; i++) if (ls->l[i].size != 4 || (ls->l[i].kind == LF_FLOAT && ls->l[i].bits != 32)) return false;
    return true;
}

static void ld_y(NGen *G, int y, IrValue v, u32 li) {
    if (vy(G, v)) x_vmovdqu_load(&G->x, y, S(G, v, li, 0));
    else x_vpbroadcastd(&G->x, y, S(G, v, li, 0));
}

static void y_const(NGen *G, int y, u32 value) {
    x_mov_imm64(&G->x, RAX, value);
    x_mov_store32(&G->x, xm(RSP, F_SCRATCH), RAX);
    x_vpbroadcastd(&G->x, y, xm(RSP, F_SCRATCH));
}

static void norm_y(NGen *G, int y, NLeaf *l) {
    if (l->kind != LF_INT || l->bits >= 32) return;
    if (l->sg) { x_vpslld_imm(&G->x, y, (u8)(32 - l->bits)); x_vpsrad_imm(&G->x, y, (u8)(32 - l->bits)); }
    else { y_const(G, 3, (1u << l->bits) - 1); x_vop_rrr(&G->x, VEX_0F, VEX_66, 0xDB, y, y, 3); }
}

// Element-wise binary on 4-byte leaves. Returns false when not handled.
static bool vec_binary(NGen *G, IrValue v, IrInst *in) {
    if (!in->varying || !all_leaves4(G, v) || !all_leaves4(G, in->a) || !all_leaves4(G, in->b)) return false;
    NLeaf *l0 = L_(G, in->a, 0);
    bool fl = l0->kind == LF_FLOAT, bl = l0->kind == LF_BOOL;
    u8 op = 0;
    int map = VEX_0F, pp = VEX_66;
    switch (in->op) {
    case IR_ADD: if (fl) { op = 0x58; pp = VEX_NP; } else if (!bl) op = 0xFE; break;
    case IR_SUB: if (fl) { op = 0x5C; pp = VEX_NP; } else if (!bl) op = 0xFA; break;
    case IR_MUL: if (fl) { op = 0x59; pp = VEX_NP; } else if (!bl) { op = 0x40; map = VEX_0F38; } break;
    case IR_DIV: if (fl) { op = 0x5E; pp = VEX_NP; } break;
    case IR_AND: if (!fl) op = 0xDB; break;
    case IR_OR:  if (!fl) op = 0xEB; break;
    case IR_XOR: if (!fl) op = 0xEF; break;
    case IR_SHL: if (!fl && !bl && nleaves(G, in->b) == nleaves(G, in->a)) { op = 0x47; map = VEX_0F38; } break;
    case IR_SHR: if (!fl && !bl && nleaves(G, in->b) == nleaves(G, in->a)) { op = l0->sg ? 0x46 : 0x45; map = VEX_0F38; } break;
    default: break;
    }
    if (!op) return false;
    for (u32 li = 0; li < nleaves(G, v); li++) {
        ld_y(G, 0, in->a, li);
        ld_y(G, 1, in->b, nleaves(G, in->b) == 1 ? 0 : li);
        x_vop_rrr(&G->x, map, pp, op, 0, 0, 1);
        norm_y(G, 0, L_(G, v, li));
        x_vmovdqu_store(&G->x, S(G, v, li, 0), 0);
    }
    return true;
}

static bool vec_compare(NGen *G, IrValue v, IrInst *in) {
    if (!in->varying || !all_leaves4(G, in->a) || !all_leaves4(G, in->b)) return false;
    NLeaf *l0 = L_(G, in->a, 0);
    for (u32 li = 0; li < nleaves(G, v); li++) {
        ld_y(G, 0, in->a, li);
        ld_y(G, 1, in->b, li);
        if (l0->kind == LF_FLOAT) {
            static const u8 pred[] = { 0x00, 0x04, 0x11, 0x12, 0x1E, 0x1D };   // EQ_OQ NEQ_UQ LT_OQ LE_OQ GT_OQ GE_OQ
            x_vcmpps(&G->x, 2, 0, 1, pred[in->op - IR_EQ]);
        } else {
            bool unsigned_order = l0->kind == LF_INT && !l0->sg && in->op != IR_EQ && in->op != IR_NE;
            if (unsigned_order) {   // flip the sign bits: unsigned order becomes signed order
                y_const(G, 3, 0x80000000u);
                x_vop_rrr(&G->x, VEX_0F, VEX_66, 0xEF, 0, 0, 3);
                x_vop_rrr(&G->x, VEX_0F, VEX_66, 0xEF, 1, 1, 3);
            }
            bool negate = false;
            switch (in->op) {
            case IR_EQ: x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x76, 2, 0, 1); break;
            case IR_NE: x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x76, 2, 0, 1); negate = true; break;
            case IR_GT: x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x66, 2, 0, 1); break;
            case IR_LT: x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x66, 2, 1, 0); break;
            case IR_LE: x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x66, 2, 0, 1); negate = true; break;
            case IR_GE: x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x66, 2, 1, 0); negate = true; break;
            }
            if (negate) {
                x_vop_rrr(&G->x, VEX_0F, VEX_66, 0x76, 3, 3, 3);   // all ones
                x_vop_rrr(&G->x, VEX_0F, VEX_66, 0xEF, 2, 2, 3);
            }
        }
        x_vmovdqu_store(&G->x, S(G, v, li, 0), 2);
    }
    return true;
}

static bool vec_select(NGen *G, IrValue v, IrInst *in) {
    if (!in->varying || !all_leaves4(G, v) || !all_leaves4(G, in->b) || !all_leaves4(G, in->c)) return false;
    u32 nc = nleaves(G, in->a);
    for (u32 li = 0; li < nleaves(G, v); li++) {
        ld_y(G, 2, in->a, nc == 1 ? 0 : li);
        ld_y(G, 0, in->b, li);
        ld_y(G, 1, in->c, li);
        x_vblendvps(&G->x, 0, 1, 0, 2);   // mask ? b : c
        x_vmovdqu_store(&G->x, S(G, v, li, 0), 0);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Scalar per-lane operations

static void int_binary_lane(NGen *G, IrInst *in, NLeaf *l, u32 node) {
    // rax = a, rcx = b; result in rax.
    X86 *x = &G->x;
    switch (in->op) {
    case IR_ADD: x_alu_rr(x, ALU_ADD, RAX, RCX); break;
    case IR_SUB: x_alu_rr(x, ALU_SUB, RAX, RCX); break;
    case IR_MUL: x_imul_rr(x, RAX, RCX); break;
    case IR_AND: x_alu_rr(x, ALU_AND, RAX, RCX); break;
    case IR_OR:  x_alu_rr(x, ALU_OR, RAX, RCX); break;
    case IR_XOR: x_alu_rr(x, ALU_XOR, RAX, RCX); break;
    case IR_SHL: case IR_SHR: {
        u32 big = x_label(x), done = x_label(x);
        x_alu_imm(x, ALU_CMP, RCX, l->bits);
        x_jcc(x, CC_AE, big);
        if (in->op == IR_SHL) x_shift_cl(x, SH_SHL, RAX);
        else x_shift_cl(x, l->sg ? SH_SAR : SH_SHR, RAX);
        x_jmp(x, done);
        x_place(x, big);
        if (in->op == IR_SHR && l->sg) x_shift_imm(x, SH_SAR, RAX, 63);
        else x_alu_rr(x, ALU_XOR, RAX, RAX);
        x_place(x, done);
    } break;
    case IR_DIV: case IR_REM: {
        // b == 0: a / 0 = 0, a % 0 = a. b == -1 (signed): a / -1 = -a (wrapping), a % -1 = 0.
        u32 zero = x_label(x), done = x_label(x), minus_one = x_label(x);
        x_test_rr(x, RCX, RCX);
        x_jcc(x, CC_E, zero);
        if (l->sg) {
            x_alu_imm(x, ALU_CMP, RCX, -1);
            x_jcc(x, CC_E, minus_one);
            x_cqo(x);
            x_f7(x, 7, RCX);
        } else {
            x_alu_rr(x, ALU_XOR, RDX, RDX);
            x_f7(x, 6, RCX);
        }
        if (in->op == IR_REM) x_mov_rr(x, RAX, RDX);
        x_jmp(x, done);
        if (l->sg) {
            x_place(x, minus_one);
            if (in->op == IR_DIV) x_neg(x, RAX);
            else x_alu_rr(x, ALU_XOR, RAX, RAX);
            x_jmp(x, done);
        }
        x_place(x, zero);
        if (in->op == IR_DIV) x_alu_rr(x, ALU_XOR, RAX, RAX);
        x_place(x, done);
    } break;
    case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL: {
        if (l->bits >= 64 || (in->op == IR_SAT_MUL && l->bits > 32)) { ng_fail(G, node, "saturating arithmetic wider than 32 bits"); return; }
        // Exact in 64 bits, then clamped.
        if (in->op == IR_SAT_ADD) x_alu_rr(x, ALU_ADD, RAX, RCX);
        else if (in->op == IR_SAT_SUB) x_alu_rr(x, ALU_SUB, RAX, RCX);
        else x_imul_rr(x, RAX, RCX);
        i64 lo = l->sg ? -(i64)(1ull << (l->bits - 1)) : 0;
        i64 hi = l->sg ? (i64)((1ull << (l->bits - 1)) - 1) : (i64)((1ull << l->bits) - 1);
        x_mov_imm64(x, RCX, (u64)lo);
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_cmov(x, CC_L, RAX, RCX);
        x_mov_imm64(x, RCX, (u64)hi);
        x_alu_rr(x, ALU_CMP, RAX, RCX);
        x_cmov(x, CC_G, RAX, RCX);
    } break;
    default:
        ng_fail(G, node, "integer operation %s", ir_op_names[in->op]);
    }
}

static void bool_result(NGen *G, int cc) {
    x_setcc(&G->x, cc, RAX);
    x_movzx8_rr(&G->x, RAX, RAX);
    x_neg(&G->x, RAX);
}

// xmm0 = a, xmm1 = b (f32, or f64 when dbl): result in xmm0.
static void float_binary_lane(NGen *G, IrInst *in, u32 node, bool dbl) {
    X86 *x = &G->x;
    switch (in->op) {
    case IR_ADD: x_fop(x, dbl, 0x58, 0, 1); break;
    case IR_SUB: x_fop(x, dbl, 0x5C, 0, 1); break;
    case IR_MUL: x_fop(x, dbl, 0x59, 0, 1); break;
    case IR_DIV: x_fop(x, dbl, 0x5E, 0, 1); break;
    case IR_REM:
        if (dbl) { call_c(G, (const void *)nh_fmod); break; }
        flush_xmm(G, 0, false); flush_xmm(G, 1, false); call_c(G, (const void *)nh_fmodf); flush_xmm(G, 0, false);
        break;
    default: ng_fail(G, node, "float operation %s", ir_op_names[in->op]);
    }
}

static void float_compare_lane(NGen *G, u8 op, bool dbl) {
    X86 *x = &G->x;
    // ucomiss: unordered sets ZF, PF and CF.
    switch (op) {
    case IR_EQ:
        x_ucomis(x, dbl, 0, 1);
        x_setcc(x, CC_E, RAX);
        x_setcc(x, CC_NP, RCX);
        x_alu_rr(x, ALU_AND, RAX, RCX);
        x_movzx8_rr(x, RAX, RAX);
        x_neg(x, RAX);
        return;
    case IR_NE:
        x_ucomis(x, dbl, 0, 1);
        x_setcc(x, CC_NE, RAX);
        x_setcc(x, CC_P, RCX);
        x_alu_rr(x, ALU_OR, RAX, RCX);
        x_movzx8_rr(x, RAX, RAX);
        x_neg(x, RAX);
        return;
    case IR_LT: x_ucomis(x, dbl, 1, 0); bool_result(G, CC_A); return;    // b > a
    case IR_LE: x_ucomis(x, dbl, 1, 0); bool_result(G, CC_AE); return;
    case IR_GT: x_ucomis(x, dbl, 0, 1); bool_result(G, CC_A); return;
    case IR_GE: x_ucomis(x, dbl, 0, 1); bool_result(G, CC_AE); return;
    }
}

// xmm0 = min/max(xmm0, xmm1) by the Lane rule: a NaN operand gives the other.
static void float_min_max_lane(NGen *G, bool is_max, bool dbl) {
    X86 *x = &G->x;
    u32 take_b = x_label(x), done = x_label(x);
    x_ucomis(x, dbl, 0, 0);
    x_jcc(x, CC_P, take_b);   // a is NaN
    if (is_max) x_ucomis(x, dbl, 1, 0);   // b > a ?
    else x_ucomis(x, dbl, 0, 1);          // a > b ?
    x_jcc(x, CC_A, take_b);
    x_jmp(x, done);
    x_place(x, take_b);
    x_sse_rr(x, 0, 0x0F28, 0, 1, false);    // movaps xmm0, xmm1
    x_place(x, done);
}

// Loads leaf lane as an integer, or a float in xmm, depending on the leaf.
static void ld_any(NGen *G, int r, int xr, IrValue v, u32 li, u32 k) {
    if (L_(G, v, li)->kind == LF_FLOAT) ld_f(G, xr, v, li, k);
    else ld_int(G, r, v, li, k);
}

static void gen_convert_lane(NGen *G, IrInst *in, IrValue v, u32 li, u32 k) {
    X86 *x = &G->x;
    NLeaf *fl = L_(G, in->a, li), *tl = L_(G, v, li);
    u32 ka = vy(G, in->a) ? k : 0;
    bool fd = fl->kind == LF_FLOAT && fl->bits == 64, td = tl->kind == LF_FLOAT && tl->bits == 64;
    if (tl->kind == LF_BOOL) {
        ld_any(G, RAX, 0, in->a, li, ka);
        if (fl->kind == LF_FLOAT) {
            x_alu_rr(x, ALU_XOR, RCX, RCX);
            x_movq_x_r(x, 1, RCX);
            x_ucomis(x, fd, 0, 1);
            x_setcc(x, CC_NE, RAX);
            x_setcc(x, CC_P, RCX);
            x_alu_rr(x, ALU_OR, RAX, RCX);
            x_movzx8_rr(x, RAX, RAX);
            x_neg(x, RAX);
        } else {
            x_test_rr(x, RAX, RAX);
            bool_result(G, CC_NE);
        }
        st_int(G, v, li, k, RAX);
        return;
    }
    if (tl->kind == LF_FLOAT) {
        if (fl->kind == LF_FLOAT) {
            // f32 -> f64 under DAZ (a denormal f32 reads as zero); f64 -> f32 under FTZ.
            ld_f(G, 0, in->a, li, ka);
            if (fd && !td) x_cvtsd2ss(x, 0, 0);
            if (!fd && td) x_cvtss2sd(x, 0, 0);
            st_f(G, v, li, k, 0);
            return;
        }
        ld_int(G, RAX, in->a, li, ka);
        if (fl->kind == LF_BOOL) x_alu_imm(x, ALU_AND, RAX, 1);
        if (fl->bits > 32 && fl->kind == LF_INT && !(td && fl->sg)) {
            // Through double, like the interpreter: (float)(double)v.
            x_mov_rr(x, RCX, RAX);
            call_c(G, td ? (const void *)nh_u64_to_f64 : fl->sg ? (const void *)nh_i64_to_f32 : (const void *)nh_u64_to_f32);
        } else {
            x_cvtsi2s(x, td, 0, RAX);
        }
        st_f(G, v, li, k, 0);
        return;
    }
    if (fl->kind == LF_FLOAT) {
        ld_f(G, 0, in->a, li, ka);
        if (!fd) {
            flush_xmm(G, 0, false);
            x_cvtss2sd(x, 0, 0);
        }
        x_mov_imm64(x, RDX, tl->bits);
        x_mov_imm64(x, R8, tl->sg);
        call_c(G, (const void *)nh_f2i);
        st_int(G, v, li, k, RAX);
        return;
    }
    ld_int(G, RAX, in->a, li, ka);
    if (fl->kind == LF_BOOL) x_alu_imm(x, ALU_AND, RAX, 1);
    if (in->imm == CONV_SAT && fl->kind == LF_INT) {
        u32 tb = tl->bits;
        if (fl->sg) {
            i64 lo = tl->sg ? (tb >= 64 ? INT64_MIN : -(i64)(1ull << (tb - 1))) : 0;
            x_mov_imm64(x, RCX, (u64)lo);
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_cmov(x, CC_L, RAX, RCX);
            if (tb < 64 || tl->sg) {
                i64 hi = tl->sg ? (tb >= 64 ? INT64_MAX : (i64)((1ull << (tb - 1)) - 1)) : (i64)((1ull << tb) - 1);
                x_mov_imm64(x, RCX, (u64)hi);
                x_alu_rr(x, ALU_CMP, RAX, RCX);
                x_cmov(x, CC_G, RAX, RCX);
            }
        } else {
            u64 hi = tl->sg ? (tb >= 64 ? (u64)INT64_MAX : (1ull << (tb - 1)) - 1) : (tb >= 64 ? UINT64_MAX : (1ull << tb) - 1);
            x_mov_imm64(x, RCX, hi);
            x_alu_rr(x, ALU_CMP, RAX, RCX);
            x_cmov(x, CC_A, RAX, RCX);
        }
    }
    st_int(G, v, li, k, RAX);
}

// Writes one lane of a value into memory layout at [base + off].
static void lane_to_mem(NGen *G, IrValue v, u32 k, int base, i32 off) {
    X86 *x = &G->x;
    NLeaves *ls = leaves(G, vt_(G, v));
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        XMem dst = xm(base, off + (i32)l->mem_off);
        if (l->kind == LF_BOOL) {
            x_mov_load32(x, RAX, S(G, v, li, vy(G, v) ? k : 0));
            x_alu_imm(x, ALU_AND, RAX, 1);
            x_mov_store8(x, dst, RAX);
            continue;
        }
        if (l->size == 8) x_mov_load64(x, RAX, S(G, v, li, vy(G, v) ? k : 0));
        else x_mov_load32(x, RAX, S(G, v, li, vy(G, v) ? k : 0));
        switch (l->mem_size) {
        case 1: x_mov_store8(x, dst, RAX); break;
        case 2: x_mov_store16(x, dst, RAX); break;
        case 4: x_mov_store32(x, dst, RAX); break;
        default: x_mov_store64(x, dst, RAX); break;
        }
    }
}

// Reads one lane of a value from memory layout at [base + off].
static void mem_to_lane(NGen *G, IrValue v, u32 k, int base, i32 off) {
    X86 *x = &G->x;
    NLeaves *ls = leaves(G, vt_(G, v));
    for (u32 li = 0; li < ls->n; li++) {
        NLeaf *l = &ls->l[li];
        XMem src = xm(base, off + (i32)l->mem_off);
        if (l->kind == LF_BOOL) {
            x_movzx8_load(x, RAX, src);
            x_neg(x, RAX);
            x_mov_store32(x, S(G, v, li, k), RAX);
            continue;
        }
        if (l->kind == LF_FLOAT) {
            if (l->size == 8) x_mov_load64(x, RAX, src); else x_mov_load32(x, RAX, src);
            if (l->size == 8) x_mov_store64(x, S(G, v, li, k), RAX); else x_mov_store32(x, S(G, v, li, k), RAX);
            continue;
        }
        switch (l->mem_size) {
        case 1: if (l->sg) x_movsx8_load(x, RAX, src); else x_movzx8_load(x, RAX, src); break;
        case 2: if (l->sg) x_movsx16_load(x, RAX, src); else x_movzx16_load(x, RAX, src); break;
        case 4: if (l->sg) x_movsxd_load(x, RAX, src); else x_mov_load32(x, RAX, src); break;
        default: x_mov_load64(x, RAX, src); break;
        }
        st_int(G, v, li, k, RAX);
    }
}

// The first leaf index of member `index` of an aggregate type.
static u32 member_leaf(NGen *G, TypeId agg, u32 index) {
    const Type ty = *type_get(G->t, agg);
    switch ((TypeKind)ty.kind) {
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = G->c->syms[ty.decl];
        u32 n = 0;
        for (u32 i = 0; i < index; i++) n += leaves(G, s->fields[i].type)->n;
        return n;
    }
    case TY_TUPLE: {
        u32 n = 0;
        for (u32 i = 0; i < index; i++) n += leaves(G, type_tuple_elem(G->t, agg, i))->n;
        return n;
    }
    case TY_SLICE: return index;
    case TY_MATRIX: return index * ty.bits;
    default: return index * leaves(G, ty.elem)->n;   // vectors and arrays
    }
}

// ---------------------------------------------------------------------------
// Reductions and other cross-lane operations

static void identity_to(NGen *G, NLeaf *l, u32 kind, int r) {
    u64 v = 0;
    if (l->kind == LF_FLOAT && l->bits == 64) {
        double d = kind == RED_ADD ? 0.0 : kind == RED_MIN ? INFINITY : -INFINITY;
        memcpy(&v, &d, 8);
    } else if (l->kind == LF_FLOAT) {
        float f = kind == RED_ADD ? 0.0f : kind == RED_MIN ? INFINITY : -INFINITY;
        u32 b;
        memcpy(&b, &f, 4);
        v = b;
    } else if (l->kind == LF_BOOL) {
        v = kind == RED_AND ? ~0ull : 0;
    } else if (kind == RED_AND) {
        v = ~0ull;
    } else if (kind == RED_MIN) {
        v = l->sg ? (l->bits >= 64 ? (u64)INT64_MAX : (1ull << (l->bits - 1)) - 1) : (l->bits >= 64 ? ~0ull : (1ull << l->bits) - 1);
    } else if (kind == RED_MAX) {
        v = l->sg ? (u64)(l->bits >= 64 ? INT64_MIN : -(i64)(1ull << (l->bits - 1))) : 0;
    }
    x_mov_imm64(&G->x, r, v);
    if (l->kind == LF_INT) norm_reg(G, r, l);
}

// t[i] = combine(t[i], t[j]) on scratch entries of 8 bytes each.
static void combine_scratch(NGen *G, NLeaf *l, u32 kind, u32 i, u32 j) {
    X86 *x = &G->x;
    XMem a = xm(RSP, F_SCRATCH + 64 + (i32)(i * 8)), b = xm(RSP, F_SCRATCH + 64 + (i32)(j * 8));
    if (l->kind == LF_FLOAT) {
        bool dbl = l->bits == 64;
        if (dbl) { x_movsd_load(x, 0, a); x_movsd_load(x, 1, b); }
        else { x_movss_load(x, 0, a); x_movss_load(x, 1, b); }
        if (kind == RED_ADD) x_fop(x, dbl, 0x58, 0, 1);
        else float_min_max_lane(G, kind == RED_MAX, dbl);
        if (dbl) x_movsd_store(x, a, 0); else x_movss_store(x, a, 0);
        return;
    }
    x_mov_load64(x, RAX, a);
    x_mov_load64(x, RCX, b);
    switch (kind) {
    case RED_ADD: x_alu_rr(x, ALU_ADD, RAX, RCX); norm_reg(G, RAX, l); break;
    case RED_AND: x_alu_rr(x, ALU_AND, RAX, RCX); break;
    case RED_OR:  x_alu_rr(x, ALU_OR, RAX, RCX); break;
    case RED_MIN: x_alu_rr(x, ALU_CMP, RCX, RAX); x_cmov(x, l->sg ? CC_L : CC_B, RAX, RCX); break;
    case RED_MAX: x_alu_rr(x, ALU_CMP, RCX, RAX); x_cmov(x, l->sg ? CC_G : CC_A, RAX, RCX); break;
    }
    x_mov_store64(x, a, RAX);
}

static void gen_reduce(NGen *G, IrValue v, IrInst *in) {
    X86 *x = &G->x;
    for (u32 li = 0; li < nleaves(G, v); li++) {
        NLeaf *l = L_(G, v, li);
        // Active lanes, or the identity, into 8 scratch entries.
        for (u32 k = 0; k < NL; k++) {
            u32 use_identity = x_label(x), next = x_label(x);
            if (in->c) {
                x_cmp_mem32_imm(x, S(G, in->c, 0, vy(G, in->c) ? k : 0), 0);
                x_jcc(x, CC_E, use_identity);
            }
            if (l->kind == LF_FLOAT) {
                if (l->size == 8) x_mov_load64(x, RAX, S(G, in->a, li, vy(G, in->a) ? k : 0));
                else x_mov_load32(x, RAX, S(G, in->a, li, vy(G, in->a) ? k : 0));
            }
            else ld_int(G, RAX, in->a, li, vy(G, in->a) ? k : 0);
            x_jmp(x, next);
            x_place(x, use_identity);
            identity_to(G, l, in->imm, RAX);
            x_place(x, next);
            x_mov_store64(x, xm(RSP, F_SCRATCH + 64 + (i32)(k * 8)), RAX);
        }
        for (u32 s = 1; s < NL; s *= 2) for (u32 i = 0; i + s < NL; i += 2 * s) combine_scratch(G, l, in->imm, i, i + s);
        x_mov_load64(x, RAX, xm(RSP, F_SCRATCH + 64));
        if (l->size == 8) x_mov_store64(x, S(G, v, li, 0), RAX); else x_mov_store32(x, S(G, v, li, 0), RAX);
    }
}

// rax = bit k set for every lane where `a` (or true) and the mask are on.
static void lane_bits(NGen *G, IrValue a, IrValue mask) {
    X86 *x = &G->x;
    x_alu_rr(x, ALU_XOR, R8, R8);
    for (u32 k = 0; k < NL; k++) {
        if (a) x_mov_load32(x, RAX, S(G, a, 0, vy(G, a) ? k : 0));
        else x_mov_imm64(x, RAX, 0xFFFFFFFFu);
        if (mask) {
            x_mov_load32(x, RCX, S(G, mask, 0, vy(G, mask) ? k : 0));
            x_alu_rr(x, ALU_AND, RAX, RCX);
        }
        x_alu_imm(x, ALU_AND, RAX, 1);
        x_shift_imm(x, SH_SHL, RAX, (u8)k);
        x_alu_rr(x, ALU_OR, R8, RAX);
    }
    x_mov_rr(x, RAX, R8);
}

// Copies lane `rax` (0..7) of value src, leaf by leaf, into uniform/lane k of dst.
static void copy_from_lane_reg(NGen *G, IrValue dst, u32 k, IrValue src) {
    X86 *x = &G->x;
    for (u32 li = 0; li < nleaves(G, src); li++) {
        u32 size = L_(G, src, li)->size;
        if (!vy(G, src)) { copy_lane_raw(G, S(G, dst, li, k), S(G, src, li, 0), size); continue; }
        x_mov_rr(x, R10, RAX);
        x_mov_imm64(x, RCX, size);
        x_imul_rr(x, R10, RCX);
        XMem srcm = S(G, src, li, 0);
        srcm.index = R10;
        if (size == 8) { x_mov_load64(x, RCX, srcm); x_mov_store64(x, S(G, dst, li, k), RCX); }
        else { x_mov_load32(x, RCX, srcm); x_mov_store32(x, S(G, dst, li, k), RCX); }
    }
}
