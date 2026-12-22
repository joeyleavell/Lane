// llvm.c: the release backend (lane build --release; spec/llvm-backend.md).
//
// The same IR the x86 backend compiles, emitted as LLVM's textual IR and
// compiled by clang (LLVM's optimizer and its x86 code generator). The program
// links with the same CPU runtime: lane_main, and kernels that cpu.dispatch
// hands to the runtime's pools, have the LaneFn signature (lane_cpu.h).
//
// Values. A uniform value is its LLVM type: bool i1, an N-bit integer iN,
// f32 float, f64 double, pointers ptr, a vector or array [n x T], a matrix
// [columns x [rows x T]], a slice { ptr, i64 }, a struct a named struct, a
// union its storage words. A varying value has the same shape with every
// scalar leaf an <8 x T> (AVX2's gang): structure of arrays. Masks are
// <8 x i1>. A uniform operand of a varying instruction is broadcast where it
// is used. A uniform aggregate of more than 64 bytes is held in memory instead
// (ll_mem: "memory values").
//
// Functions. A Lane function is an internal LLVM function: its parameters,
// then the dispatch context (ptr), then (SPMD code) the entry mask. A kernel
// also gets a LaneFn wrapper that runs its gangs and workgroups as the x86
// backend's kernels do (ctx->gang_end, ctx->group_end). Failures (bounds,
// expect, unreachable) are recorded in the context, as native code does, and
// every function that can fail returns at once; its callers check.
//
// Semantics are the interpreter's: integer division by zero gives 0, shifts past
// the width give 0, float min/max prefer the non-NaN operand, conversions
// saturate, reductions combine in a fixed tree order. No fast-math: f32 code
// runs with FTZ/DAZ set (the runtime's MXCSR), and f64 code under the default
// MXCSR (ll_strict), as native code does.
//
// Also here: debug info (CodeView, ll_dbg_*), compiling in partitions with
// ThinLTO (llvm_compile), and kernels loaded into the compiler for
// lane test --native --release (llvm_jit_kernel). Not yet: the built-in
// textures in executables (as in the x86 backend), vertex and fragment stages.

// Whether this build goes through LLVM: lane build --release (or --backend llvm), which
// child builds inherit through LANE_BACKEND. (getenv misses SetEnvironmentVariable.)
static bool llvm_selected(void) {
    char b[16];
    DWORD n = GetEnvironmentVariableA("LANE_BACKEND", b, sizeof b);
    return n && n < sizeof b && strcmp(b, "llvm") == 0;
}

// LLVM's optimization level for release code: LANE_LLVM_OPT (0-3, s) or -O3.
static const char *llvm_opt_flag(void) {
    const char *o = getenv("LANE_LLVM_OPT");
    if (o && (!strcmp(o, "0") || !strcmp(o, "1") || !strcmp(o, "2") || !strcmp(o, "3") || !strcmp(o, "s"))) {
        static char flag[8];
        snprintf(flag, sizeof flag, "-O%s", o);
        return flag;
    }
    return "-O3";
}

typedef struct LBuf {
    char *p;
    u64   n, cap;
} LBuf;

static void lb_reserve(LBuf *b, u64 extra) {
    if (b->n + extra + 1 <= b->cap) return;
    u64 cap = b->cap ? b->cap * 2 : 4096;
    while (cap < b->n + extra + 1) cap *= 2;
    b->p = realloc(b->p, cap);
    b->cap = cap;
}

static void lb_put(LBuf *b, const char *s) {
    u64 n = strlen(s);
    lb_reserve(b, n);
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

static void lb_vprintf(LBuf *b, const char *fmt, va_list ap) {
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap2);
    va_end(ap2);
    if (n < 0) return;
    lb_reserve(b, (u64)n);
    vsnprintf(b->p + b->n, (size_t)n + 1, fmt, ap);
    b->n += (u64)n;
}

static void lb_printf(LBuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    lb_vprintf(b, fmt, ap);
    va_end(ap);
}

// A scalar leaf of a type: where it is in the LLVM value (indices) and in memory.
typedef struct LLeaf {
    TypeId t;          // the leaf's Lane type (a scalar)
    u32    off;        // byte offset in memory layout
    u8     depth;
    u32    path[12];   // extractvalue indices
} LLeaf;

typedef struct LLeaves {
    LLeaf *l;
    u32    n;
    u8     state;      // 0 not made, 1 made, 2 cannot be represented
    u8     plain;      // memory layout is LLVM's layout of the type: one load or store
} LLeaves;

enum { LK_INT, LK_FLOAT, LK_BOOL, LK_PTR, LK_OTHER };

typedef struct LSc {
    u8  k;
    u8  sg;
    u16 bits;
} LSc;

typedef struct LL {
    NGen     *G;           // shared with the x86 backend: strings, module variables, externs
    Checker  *c;
    IrModule *m;
    Types    *t;
    Arena    *arena;
    bool      failed;
    bool      jit;         // lane test --native: code loaded into the compiler (llvm_jit_kernel)
    bool      strict;      // the function computes with f64: strictfp, MXCSR switched (ll_strict)
    // Debug info (ll_dbg_*): metadata after the code; the function's DISubprogram; the last location.
    bool      dbg;
    LBuf      meta;
    u32       md;          // the next metadata number
    u32       dbg_sp, dbg_node, dbg_loc;
    const char **dbg_paths;
    u32       *dbg_files, dbg_file_count;
    u8        csr;         // in a strict function: the MXCSR mode here (0 unknown, 1 default, 2 flush-to-zero)
    LBuf      head;        // types and declarations
    LBuf      code;        // functions
    // Types: LLVM text per Lane type, uniform and varying.
    const char **ty[2];
    u32        ty_cap;
    LLeaves   *lv;
    u32        lv_cap;
    // Declarations made (intrinsics, helpers), by name.
    const char **decls;
    u32        decl_count, decl_cap;
    // Functions: which are queued, their LLVM names, whether they can fail.
    u8        *queued;
    const char **fname;
    u32       *queue, queue_count;
    u8        *may_fail;   // 0 unknown, 1 cannot, 2 can
    u8        *wrapped;    // kernels: a LaneFn wrapper is made
    u8        *thunk;      // functions used as values: a LaneFn thunk is made
    // The function being emitted.
    IrFunc    *f;
    u32        fi;
    u32        tmp;
    u32        block;      // IR block being emitted
    LBuf      *blocks;     // per IR block: its code after the phis
    const char **end_label;   // per IR block: the LLVM block its terminator is in
    LBuf      *out;        // where instructions go now
    LBuf       entry;      // allocas, at the start of the entry block
    const char **vname;    // per value: its LLVM operand (uniform or varying, as the IR says)
    const char ***phi_in;  // per phi: per predecessor, its incoming operand
    const char **phi_tmp;  // per phi held in memory: where its predecessors copy their operands
    u8        *lazy_ea;    // per IR_ELEM_ADDR: only dense accesses through a linear index use it (ll_lazy_ea)
    IrValue    allon;      // a mask known to have every lane on here (ll_version: the all-on copy)
    u32        epoch;      // where cached broadcasts are valid (a block, or one copy of a versioned stretch)
    u8        *reach;      // per block: reachable from the entry
    const char **bc;       // per value: its broadcast in the current block
    u32       *bc_block;   // block + 1 the broadcast is valid in
    bool       need_fret;  // a block that returns after a failure
    u32        cur_node;
} LL;

static const char *ls(LL *L, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap2);
    va_end(ap2);
    char *s = arena_array(L->arena, char, (u64)(n < 0 ? 0 : n) + 1);
    vsnprintf(s, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return s;
}

static void ll_fail(LL *L, u32 node, const char *fmt, ...) {
    char msg[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof msg, fmt, args);
    va_end(args);
    if (!node) node = L->cur_node;
    if (L->f && node) {
        Unit *u = &L->c->modules[L->f->module]->units[L->f->unit];
        u32 tok = u->ast.token[node];
        diag_emit(L->c->diags, DIAG_ERROR, 701, u->file, u->toks.offset[tok], u->toks.length[tok],
                  "not supported by the LLVM backend yet: %s", msg);
    } else {
        diag_emit(L->c->diags, DIAG_ERROR, 701, 0, 0, 0, "not supported by the LLVM backend yet: %s", msg);
    }
    L->failed = true;
}

static const char *ll_strict(LL *L, const char *text);
static void ll_declare(LL *L, const char *name, const char *decl);

// Every function: uwtable for the runtime's backtraces; f32 denormals flush (MXCSR FTZ/DAZ).
// #1: a function that computes with f64 (ll_strict); #2: calls in one.
// (target-cpu: so code generated at link time, under LTO, is AVX2 code too.)
#define LL_ATTRIBUTES "\nattributes #0 = { nounwind uwtable \"target-cpu\"=\"x86-64-v3\" \"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\" }\n" \
    "attributes #1 = { nounwind uwtable strictfp \"target-cpu\"=\"x86-64-v3\" \"denormal-fp-math-f32\"=\"preserve-sign,preserve-sign\" }\n" \
    "attributes #2 = { strictfp noinline }\n"

static u32 ll_dbg_loc(LL *L);

// One instruction: through ll_strict in a strict function, with its source location.
static void ll_emit(LL *L, const char *name, const char *text) {
    const char *x = L->strict ? ll_strict(L, text) : text;
    u32 loc = L->dbg_sp ? ll_dbg_loc(L) : 0;
    if (name) lb_printf(L->out, "  %s = %s", name, x);
    else lb_printf(L->out, "  %s", x);
    if (loc) lb_printf(L->out, ", !dbg !%u", loc);
    lb_put(L->out, "\n");
}

// An instruction with a result: "  %tN = text", returns "%tN".
static const char *E(LL *L, const char *fmt, ...) {
    const char *name = ls(L, "%%t%u", L->tmp++);
    va_list ap;
    va_start(ap, fmt);
    LBuf t = { 0 };
    lb_vprintf(&t, fmt, ap);
    va_end(ap);
    ll_emit(L, name, t.p ? t.p : "");
    free(t.p);
    return name;
}

// An instruction without a result.
static void EV(LL *L, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    LBuf t = { 0 };
    lb_vprintf(&t, fmt, ap);
    va_end(ap);
    ll_emit(L, NULL, t.p ? t.p : "");
    free(t.p);
}

// ---------------------------------------------------------------------------
// f64 (ll_strict). Lane's f32 flushes denormals and its f64 does not; one MXCSR
// holds both modes. Code runs flush-to-zero (the runtime's context), and in a
// function that computes with f64 the MXCSR goes to the default mode around f64
// operations, as the x86 backend switches it. So that LLVM keeps every operation
// on its side of a switch, such a function is strictfp: its floating-point
// operations become constrained intrinsics (rewritten here, as they are emitted),
// its calls are not inlined, and it calls and returns in flush-to-zero.

static void st_span(const char *s, const char *e, char *out, u32 cap) {
    u32 n = (u32)(e - s) < cap - 1 ? (u32)(e - s) : cap - 1;
    memcpy(out, s, n);
    out[n] = 0;
}
// A type at *p ("<8 x double>", "float"), into out.
static void st_type(const char **p, char *out, u32 cap) {
    const char *s = *p, *e = s;
    if (*e == '<') { while (*e && *e != '>') e++; if (*e) e++; }
    else while (*e && *e != ' ' && *e != ',' && *e != ')') e++;
    st_span(s, e, out, cap);
    while (*e == ' ') e++;
    *p = e;
}
// The operand at *p, up to a top-level ',' or the end.
static void st_operand(const char **p, char *out, u32 cap) {
    const char *s = *p, *e = s;
    int depth = 0;
    while (*e && !(depth == 0 && *e == ',')) {
        if (*e == '(' || *e == '<' || *e == '[' || *e == '{') depth++;
        else if (*e == ')' || *e == '>' || *e == ']' || *e == '}') depth--;
        e++;
    }
    const char *end = e;
    while (end > s && end[-1] == ' ') end--;
    st_span(s, end, out, cap);
    while (*e == ',' || *e == ' ') e++;
    *p = e;
}
// An intrinsic's name for a type: f32, f64, v8f32, i64, v8i64 ...
static const char *st_suffix(LL *L, const char *ty) {
    if (ty[0] != '<') return !strcmp(ty, "double") ? "f64" : !strcmp(ty, "float") ? "f32" : ty;
    const char *e = strstr(ty, " x ");
    char el[16];
    st_span(e ? e + 3 : ty, ty + strlen(ty) - 1, el, sizeof el);
    return ls(L, "v%u%s", (u32)strtoul(ty + 1, NULL, 10), !strcmp(el, "double") ? "f64" : !strcmp(el, "float") ? "f32" : el);
}

static void ll_csr(LL *L, u8 mode) {
    if (L->csr == mode) return;
    L->csr = mode;
    bool s = L->strict;
    L->strict = false;
    ll_declare(L, "@llvm.x86.sse.ldmxcsr", "declare void @llvm.x86.sse.ldmxcsr(ptr)");
    const char *f = E(L, "getelementptr i8, ptr %%ctx, i64 %d", mode == 1 ? CTX_OFF(csr_default) : CTX_OFF(csr_ftz));
    EV(L, "call void @llvm.x86.sse.ldmxcsr(ptr %s) #2", f);
    L->strict = s;
}

static u8 st_mode(const char *a, const char *b) { return strstr(a, "double") || (b && strstr(b, "double")) ? 1 : 2; }

static const char *ll_strict(LL *L, const char *t) {
    static const char *bin[] = { "fadd ", "fsub ", "fmul ", "fdiv ", "frem " };
    char a[512], b[512], c3[512], ty[64], ty2[64];
    const char *ex = "metadata !\"fpexcept.ignore\"", *rn = "metadata !\"round.tonearest\"";
    for (u32 k = 0; k < ARRAY_COUNT(bin); k++) {
        if (strncmp(t, bin[k], 5)) continue;
        const char *p = t + 5;
        st_type(&p, ty, sizeof ty);
        st_operand(&p, a, sizeof a);
        st_operand(&p, b, sizeof b);
        ll_csr(L, st_mode(ty, NULL));
        char op[8];
        st_span(t, t + 4, op, sizeof op);
        const char *fn = ls(L, "@llvm.experimental.constrained.%s.%s", op, st_suffix(L, ty));
        ll_declare(L, fn, ls(L, "declare %s %s(%s, %s, metadata, metadata)", ty, fn, ty, ty));
        return ls(L, "call %s %s(%s %s, %s %s, %s, %s) #2", ty, fn, ty, a, ty, b, rn, ex);
    }
    if (!strncmp(t, "fcmp ", 5)) {
        const char *p = t + 5, *ps = p;
        while (*p && *p != ' ') p++;
        char pred[16];
        st_span(ps, p, pred, sizeof pred);
        p++;
        st_type(&p, ty, sizeof ty);
        st_operand(&p, a, sizeof a);
        st_operand(&p, b, sizeof b);
        if (!strcmp(pred, "true") || !strcmp(pred, "false")) return t;
        ll_csr(L, st_mode(ty, NULL));
        const char *rt = ty[0] == '<' ? ls(L, "<%u x i1>", (u32)strtoul(ty + 1, NULL, 10)) : "i1";
        const char *fn = ls(L, "@llvm.experimental.constrained.fcmp.%s", st_suffix(L, ty));
        ll_declare(L, fn, ls(L, "declare %s %s(%s, %s, metadata, metadata)", rt, fn, ty, ty));
        return ls(L, "call %s %s(%s %s, %s %s, metadata !\"%s\", %s) #2", rt, fn, ty, a, ty, b, pred, ex);
    }
    static const char *conv[] = { "fpext ", "fptrunc ", "sitofp ", "uitofp " };
    for (u32 k = 0; k < ARRAY_COUNT(conv); k++) {
        size_t n = strlen(conv[k]);
        if (strncmp(t, conv[k], n)) continue;
        const char *p = t + n;
        st_type(&p, ty, sizeof ty);
        const char *to = strstr(p, " to ");
        if (!to) return t;
        st_span(p, to, a, sizeof a);
        snprintf(ty2, sizeof ty2, "%s", to + 4);
        ll_csr(L, st_mode(ty, ty2));
        char op[16];
        st_span(t, t + n - 1, op, sizeof op);
        const char *fn = ls(L, "@llvm.experimental.constrained.%s.%s.%s", op, st_suffix(L, ty2), st_suffix(L, ty));
        bool rounds = k != 0;
        ll_declare(L, fn, ls(L, "declare %s %s(%s,%s metadata)", ty2, fn, ty, rounds ? " metadata," : ""));
        return rounds ? ls(L, "call %s %s(%s %s, %s, %s) #2", ty2, fn, ty, a, rn, ex) : ls(L, "call %s %s(%s %s, %s) #2", ty2, fn, ty, a, ex);
    }
    if (!strncmp(t, "call ", 5)) {
        // FP intrinsics: their constrained forms. Other calls: in flush-to-zero, not inlined.
        static const struct { const char *name; u8 nargs; bool rounds; } fp[] = {
            { "sqrt", 1, true }, { "fma", 3, true }, { "floor", 1, false }, { "ceil", 1, false }, { "round", 1, false },
            { "roundeven", 1, false }, { "trunc", 1, false }, { "rint", 1, true }, { "nearbyint", 1, true },
            { "minnum", 2, false }, { "maxnum", 2, false },
        };
        static const char *plain[] = {   // not floating point, or not affected by the mode
            "experimental.", "x86.sse.ldmxcsr", "memcpy", "memset", "memmove", "masked.", "fabs", "copysign", "ctpop", "cttz",
            "ctlz", "x86.avx2", "x86.avx.", "vector.reduce.add", "vector.reduce.and", "vector.reduce.or", "vector.reduce.xor", "vector.reduce.umin",
            "vector.reduce.umax", "vector.reduce.smin", "vector.reduce.smax", "umin", "umax", "smin", "smax", "abs", "fshl", "fshr",
            "bitreverse", "bswap", "sadd", "uadd", "ssub", "usub", "umul", "smul", "fptosi.sat", "fptoui.sat",
        };
        const char *at = strstr(t, "@llvm.");
        if (at) {
            for (u32 k = 0; k < ARRAY_COUNT(fp); k++) {
                size_t n = strlen(fp[k].name);
                if (strncmp(at + 6, fp[k].name, n) || at[6 + n] != '.') continue;
                const char *p = t + 5;
                st_type(&p, ty, sizeof ty);
                const char *open = strchr(at, '(');
                if (!open) return t;
                p = open + 1;
                st_operand(&p, a, sizeof a);
                if (fp[k].nargs > 1) st_operand(&p, b, sizeof b);
                if (fp[k].nargs > 2) st_operand(&p, c3, sizeof c3);
                size_t al = strlen(fp[k].nargs == 1 ? a : fp[k].nargs == 2 ? b : c3);
                char *last = fp[k].nargs == 1 ? a : fp[k].nargs == 2 ? b : c3;
                if (al && last[al - 1] == ')') last[al - 1] = 0;   // (the call's closing parenthesis)
                ll_csr(L, st_mode(ty, NULL));
                const char *fn = ls(L, "@llvm.experimental.constrained.%s.%s", fp[k].name, st_suffix(L, ty));
                const char *args = fp[k].nargs == 3 ? ls(L, "%s, %s, %s", a, b, c3) : fp[k].nargs == 2 ? ls(L, "%s, %s", a, b) : a;
                const char *pt = fp[k].nargs == 3 ? ls(L, "%s, %s, %s", ty, ty, ty) : fp[k].nargs == 2 ? ls(L, "%s, %s", ty, ty) : ty;
                ll_declare(L, fn, ls(L, "declare %s %s(%s,%s metadata)", ty, fn, pt, fp[k].rounds ? " metadata," : ""));
                return fp[k].rounds ? ls(L, "call %s %s(%s, %s, %s) #2", ty, fn, args, rn, ex) : ls(L, "call %s %s(%s, %s) #2", ty, fn, args, ex);
            }
            for (u32 k = 0; k < ARRAY_COUNT(plain); k++) if (!strncmp(at + 6, plain[k], strlen(plain[k]))) return t;
        }
        ll_csr(L, 2);
        return ls(L, "%s #2", t);
    }
    if (!strncmp(t, "ret", 3)) ll_csr(L, 2);
    return t;
}

static const char *ll_label(LL *L) { return ls(L, "x%u", L->tmp++); }

static void ll_place(LL *L, const char *label) {
    L->csr = 0;   // (control flow meets here: the mode is not known)
    lb_printf(L->out, "%s:\n", label);
    L->end_label[L->block] = label;
}

static void ll_declare(LL *L, const char *name, const char *decl) {
    for (u32 i = 0; i < L->decl_count; i++) if (strcmp(L->decls[i], name) == 0) return;
    if (L->decl_count == L->decl_cap) {
        u32 cap = L->decl_cap ? L->decl_cap * 2 : 64;
        const char **d = arena_array(L->arena, const char *, cap);
        if (L->decl_count) memcpy(d, L->decls, sizeof(char *) * L->decl_count);
        L->decls = d;
        L->decl_cap = cap;
    }
    L->decls[L->decl_count++] = name;
    lb_printf(&L->head, "%s\n", decl);
}

// ---------------------------------------------------------------------------
// Types

static LSc lsc(LL *L, TypeId id) {
    const Type *ty = type_get(L->t, id);
    switch ((TypeKind)ty->kind) {
    case TY_BOOL: return (LSc){ LK_BOOL, 0, 1 };
    case TY_INT: return (LSc){ LK_INT, (ty->flags & TF_SIGNED) != 0, ty->bits };
    case TY_ENUM: case TY_PACKED:
        type_size(L->c, id);   // (resolves the declaration: a union's tag enum gets its backing type lazily)
        return lsc(L, L->c->syms[ty->decl]->backing);
    case TY_FLOAT: return (LSc){ LK_FLOAT, 1, ty->bits };
    case TY_PTR: case TY_FNPTR: return (LSc){ LK_PTR, 0, 64 };
    case TY_TEXTURE: case TY_SAMPLER: return (LSc){ LK_INT, 0, 32 };
    case TY_ACCEL: return (LSc){ LK_INT, 0, 64 };
    default: return (LSc){ LK_OTHER, 0, 0 };
    }
}

static const char *sc_ty(LL *L, LSc s) {
    switch (s.k) {
    case LK_BOOL: return "i1";
    case LK_INT: return ls(L, "i%u", s.bits);
    case LK_FLOAT: return s.bits == 64 ? "double" : "float";
    case LK_PTR: return "ptr";
    default: return "void";
    }
}

static const char *lvt(LL *L, const char *scalar) { return ls(L, "<%u x %s>", NL, scalar); }
static const char *sc_tyv(LL *L, LSc s, bool v) { return v ? lvt(L, sc_ty(L, s)) : sc_ty(L, s); }

static u32 mem_bytes(LSc s) {
    if (s.k == LK_BOOL) return 1;
    if (s.k == LK_PTR) return 8;
    if (s.k == LK_FLOAT) return s.bits / 8;
    return s.bits <= 8 ? 1 : s.bits <= 16 ? 2 : s.bits <= 32 ? 4 : 8;
}

static const char *ll_ty(LL *L, TypeId id, bool v);

static void ll_grow_types(LL *L, TypeId id) {
    if (id < L->ty_cap) return;
    u32 cap = L->t->count + 256;
    while (cap <= id) cap *= 2;
    for (u32 k = 0; k < 2; k++) {
        const char **n = arena_array(L->arena, const char *, cap);
        if (L->ty_cap) memcpy(n, L->ty[k], sizeof(char *) * L->ty_cap);
        L->ty[k] = n;
    }
    LLeaves *lv = arena_array(L->arena, LLeaves, cap);
    if (L->ty_cap) memcpy(lv, L->lv, sizeof(LLeaves) * L->ty_cap);
    L->lv = lv;
    L->ty_cap = cap;
}

static const char *ll_ty(LL *L, TypeId id, bool v) {
    ll_grow_types(L, id);
    if (L->ty[v][id]) return L->ty[v][id];
    Types *t = L->t;
    const Type ty = *type_get(t, id);
    const char *r = NULL;
    switch ((TypeKind)ty.kind) {
    case TY_VOID: r = "void"; break;
    case TY_BOOL: case TY_INT: case TY_ENUM: case TY_PACKED: case TY_PTR: case TY_FNPTR:
    case TY_TEXTURE: case TY_SAMPLER: case TY_ACCEL:
        r = sc_tyv(L, lsc(L, id), v);
        break;
    case TY_FLOAT:
        if (ty.bits != 32 && ty.bits != 64) { ll_fail(L, 0, "f16 and bf16 values"); r = "float"; break; }
        r = sc_tyv(L, lsc(L, id), v);
        break;
    case TY_VECTOR: case TY_ARRAY:
        r = ls(L, "[%llu x %s]", (unsigned long long)ty.count, ll_ty(L, ty.elem, v));
        break;
    case TY_MATRIX:
        r = ls(L, "[%llu x [%u x %s]]", (unsigned long long)ty.count, ty.bits, ll_ty(L, ty.elem, v));
        break;
    case TY_SLICE:
        r = v ? ls(L, "{ <%u x ptr>, <%u x i64> }", NL, NL) : "{ ptr, i64 }";
        break;
    case TY_TUPLE: {
        LBuf b = { 0 };
        lb_put(&b, "{ ");
        for (u32 i = 0; i < type_tuple_count(t, id); i++) lb_printf(&b, "%s%s", i ? ", " : "", ll_ty(L, type_tuple_elem(t, id, i), v));
        lb_put(&b, " }");
        r = ls(L, "%s", b.p);
        free(b.p);
    } break;
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = L->c->syms[ty.decl];
        type_size(L->c, id);
        r = ls(L, "%%S%u%s", id, v ? "v" : "");
        L->ty[v][id] = r;   // before the fields: a field never contains its struct by value
        LBuf b = { 0 };
        lb_printf(&b, "%s = type { ", r);
        for (u32 i = 0; i < s->field_count; i++) lb_printf(&b, "%s%s", i ? ", " : "", ll_ty(L, s->fields[i].type, v));
        lb_put(&b, " }\n");
        lb_put(&L->head, b.p);
        free(b.p);
    } break;
    case TY_UNION:
        r = ll_ty(L, union_storage(L->c, id), v);
        break;
    default:
        ll_fail(L, 0, "values of this type");
        r = "i8";
        break;
    }
    ll_grow_types(L, id);
    L->ty[v][id] = r;
    return r;
}

static void ll_leaves_into(LL *L, TypeId id, LLeaf *out, u32 *n, u32 cap, u32 base, u32 *path, u32 depth, bool *ok) {
    if (!*ok) return;
    Types *t = L->t;
    const Type ty = *type_get(t, id);
    if (depth >= 11) { *ok = false; return; }
    switch ((TypeKind)ty.kind) {
    case TY_BOOL: case TY_INT: case TY_ENUM: case TY_PACKED: case TY_PTR: case TY_FNPTR: case TY_FLOAT:
    case TY_TEXTURE: case TY_SAMPLER: case TY_ACCEL: {
        if (*n == cap || (ty.kind == TY_FLOAT && ty.bits != 32 && ty.bits != 64)) { *ok = false; return; }
        LLeaf *l = &out[(*n)++];
        l->t = id;
        l->off = base;
        l->depth = (u8)depth;
        memcpy(l->path, path, sizeof(u32) * depth);
        return;
    }
    case TY_VECTOR: case TY_ARRAY: {
        u64 es = type_size(L->c, ty.elem);
        for (u64 i = 0; i < ty.count; i++) {
            path[depth] = (u32)i;
            ll_leaves_into(L, ty.elem, out, n, cap, base + (u32)(es * i), path, depth + 1, ok);
        }
        return;
    }
    case TY_MATRIX: {
        u64 es = type_size(L->c, ty.elem);
        for (u32 c = 0; c < ty.count; c++) {
            for (u32 r = 0; r < ty.bits; r++) {
                path[depth] = c;
                path[depth + 1] = r;
                ll_leaves_into(L, ty.elem, out, n, cap, base + (u32)(es * (c * ty.bits + r)), path, depth + 2, ok);
            }
        }
        return;
    }
    case TY_SLICE:
        path[depth] = 0;
        ll_leaves_into(L, type_ptr(t, ty.elem, false), out, n, cap, base, path, depth + 1, ok);
        path[depth] = 1;
        ll_leaves_into(L, t->t_u64, out, n, cap, base + 8, path, depth + 1, ok);
        return;
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = L->c->syms[ty.decl];
        type_size(L->c, id);
        for (u32 i = 0; i < s->field_count; i++) {
            path[depth] = i;
            ll_leaves_into(L, s->fields[i].type, out, n, cap, base + (u32)s->fields[i].offset, path, depth + 1, ok);
        }
        return;
    }
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(t, id); i++) {
            path[depth] = i;
            ll_leaves_into(L, type_tuple_elem(t, id, i), out, n, cap, base + (u32)tuple_offset(L->c, id, i), path, depth + 1, ok);
        }
        return;
    case TY_UNION:
        ll_leaves_into(L, union_storage(L->c, id), out, n, cap, base, path, depth, ok);
        return;
    default:
        *ok = false;
        return;
    }
}

static LLeaves *ll_leaves(LL *L, TypeId id) {
    ll_grow_types(L, id);
    LLeaves *e = &L->lv[id];
    if (e->state) return e;
    static LLeaf tmp[8192];
    u32 n = 0, path[12];
    bool ok = id != L->t->t_void;
    ll_leaves_into(L, id, tmp, &n, ARRAY_COUNT(tmp), 0, path, 0, &ok);
    ll_grow_types(L, id);
    e = &L->lv[id];
    if (!ok) { e->state = 2; return e; }
    e->l = arena_array(L->arena, LLeaf, n + 1);
    memcpy(e->l, tmp, sizeof(LLeaf) * n);
    e->n = n;
    e->state = 1;
    e->plain = 1;
    for (u32 i = 0; i < n; i++) {
        LSc s = lsc(L, e->l[i].t);
        if (s.k == LK_BOOL || (s.k == LK_INT && s.bits != 8 && s.bits != 16 && s.bits != 32 && s.bits != 64)) e->plain = 0;
    }
    return e;
}

static const char *ll_path(LL *L, const LLeaf *l) {
    char buf[160];
    u32 n = 0;
    for (u32 i = 0; i < l->depth; i++) n += (u32)snprintf(buf + n, sizeof buf - n, ", %u", l->path[i]);
    buf[n] = 0;
    return ls(L, "%s", buf);
}

// Whether a value of the type is one scalar (no extractvalue needed).
static bool ll_scalar(LL *L, TypeId id) { return lsc(L, id).k != LK_OTHER; }

// ---------------------------------------------------------------------------
// Values

static const char *lit_of(LL *L, TypeId type, u64 bits) {
    LSc s = lsc(L, type);
    switch (s.k) {
    case LK_BOOL: return bits ? "true" : "false";
    case LK_PTR: return bits ? ls(L, "inttoptr (i64 %llu to ptr)", (unsigned long long)bits) : "null";
    case LK_FLOAT: {
        double d;
        if (s.bits == 32) { float x; u32 b = (u32)bits; memcpy(&x, &b, 4); d = (double)x; }
        else memcpy(&d, &bits, 8);
        u64 db;
        memcpy(&db, &d, 8);
        return ls(L, "0x%016llX", (unsigned long long)db);
    }
    case LK_INT: return ls(L, "%lld", (long long)norm_int(bits, s.bits, s.sg));
    default: return "zeroinitializer";
    }
}

static bool ll_is_literal(IrInst *in) {
    return in->op == IR_CONST || in->op == IR_UNDEF || in->op == IR_LANE_COUNT || in->op == IR_LANE_ID;
}

static const char *ll_lane_ids(LL *L) {
    LBuf b = { 0 };
    lb_put(&b, "<");
    for (u32 k = 0; k < NL; k++) lb_printf(&b, "%si32 %u", k ? ", " : "", k);
    lb_put(&b, ">");
    const char *r = ls(L, "%s", b.p);
    free(b.p);
    return r;
}

// A uniform value as a varying one: every scalar leaf broadcast.
static const char *ll_bcast(LL *L, const char *x, TypeId type) {
    if (strcmp(x, "zeroinitializer") == 0 || strcmp(x, "poison") == 0) return x;
    if (ll_scalar(L, type)) {
        const char *st = ll_ty(L, type, false), *vty = ll_ty(L, type, true);
        const char *a = E(L, "insertelement %s poison, %s %s, i64 0", vty, st, x);
        return E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vty, a, vty, NL);
    }
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "broadcasting a value of this type"); return "zeroinitializer"; }
    const char *ut = ll_ty(L, type, false), *vty = ll_ty(L, type, true);
    const char *r = "zeroinitializer";
    for (u32 i = 0; i < lv->n; i++) {
        const char *path = ll_path(L, &lv->l[i]);
        const char *e = E(L, "extractvalue %s %s%s", ut, x, path);
        const char *b = ll_bcast(L, e, lv->l[i].t);
        r = E(L, "insertvalue %s %s, %s %s%s", vty, r, ll_ty(L, lv->l[i].t, true), b, path);
    }
    return r;
}

static bool lvy(LL *L, IrValue v) { return v && L->f->insts[v].varying && L->f->kind != FK_FN; }
static TypeId lvtype(LL *L, IrValue v) { return L->f->insts[v].type; }

// Wide masks. A varying bool (a scalar: masks, conditions) is held as <8 x i32> lanes, 0 or -1,
// as AVX2's compares make them and its blends and movmsk read them: where IR values meet (phis,
// parameters, results, calls), and in the operations masks go through in loops (and, or, not,
// select, any). On AVX2, LLVM keeps a loop-carried <8 x i1> in 16-bit lanes and converts it at
// every use (about 10 instructions an iteration in a Mandelbrot loop). Other operations take
// the <8 x i1> lval gives (icmp slt, which LLVM folds into its use).
static bool ll_wide_ty(LL *L, TypeId t, bool v) { return v && t && type_kind(L->t, t) == TY_BOOL; }
static bool ll_wide(LL *L, IrValue v) { return v && lvy(L, v) && ll_wide_ty(L, lvtype(L, v), true); }
static const char *ll_ty(LL *L, TypeId id, bool v);
// The LLVM type of an IR value of this type: ll_ty, but wide for a varying bool.
static const char *ll_vty(LL *L, TypeId t, bool v) { return ll_wide_ty(L, t, v) ? "<8 x i32>" : ll_ty(L, t, v); }
static const char *E(LL *L, const char *fmt, ...);
static const char *ll_w2b(LL *L, const char *w) {
    if (!strcmp(w, "splat (i32 -1)")) return "splat (i1 true)";
    if (!strcmp(w, "zeroinitializer")) return w;
    return E(L, "icmp slt <8 x i32> %s, zeroinitializer", w);
}
static const char *ll_b2w(LL *L, const char *b) {
    if (!strcmp(b, "splat (i1 true)")) return "splat (i32 -1)";
    if (!strcmp(b, "zeroinitializer") || !strcmp(b, "splat (i1 false)")) return "zeroinitializer";
    return E(L, "sext <8 x i1> %s to <8 x i32>", b);
}

// Memory values. A uniform struct, tuple, array or union of more than 64 bytes is not an
// LLVM aggregate value (LLVM handles large first-class aggregates very slowly): it is a
// pointer to a copy in Lane's memory layout, in the frame, never written once made. Such
// values are passed by pointer, and a function returning one writes it where its caller
// says (its first parameter). Instructions that take one as a whole load it.
#define LL_BIG_BYTES NG_BIG_BYTES   // (the x86 backend's: function values cross between them)
static bool ll_big(LL *L, TypeId t) {
    if (!t || t == L->t->t_void) return false;
    TypeKind k = type_kind(L->t, t);
    if (k != TY_STRUCT && k != TY_RESOURCES && k != TY_TUPLE && k != TY_ARRAY && k != TY_UNION) return false;
    return type_size(L->c, t) > LL_BIG_BYTES;
}
// Whether IR value v is held in memory (its operand is a pointer).
static bool ll_mem(LL *L, IrValue v) {
    if (!v || lvy(L, v) || !ll_big(L, lvtype(L, v))) return false;
    u8 op = L->f->insts[v].op;
    return op != IR_CONST && op != IR_UNDEF;
}
static bool ll_param_mem(LL *L, IrFunc *g, u32 i) { return !(g->kind != FK_FN && g->param_varying[i]) && ll_big(L, g->param_types[i]); }
static bool ll_ret_mem(LL *L, IrFunc *g) { return g->ret && !(g->kind != FK_FN && g->ret_varying) && ll_big(L, g->ret); }
static const char *mem_load(LL *L, const char *p, TypeId type);
static void mem_store(LL *L, const char *p, const char *x, TypeId type);

static const char *ll_mem_new(LL *L, TypeId t) {
    const char *name = ls(L, "%%m%u", L->tmp++);
    lb_printf(&L->entry, "  %s = alloca [%llu x i8], align 16\n", name, (unsigned long long)type_size(L->c, t));
    return name;
}
static void ll_memcpy(LL *L, const char *dst, const char *src, u64 n) {
    ll_declare(L, "@llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)");
    EV(L, "call void @llvm.memcpy.p0.p0.i64(ptr align 1 %s, ptr align 1 %s, i64 %llu, i1 false)", dst, src, (unsigned long long)n);
}
static void ll_memmove(LL *L, const char *dst, const char *src, u64 n) {
    ll_declare(L, "@llvm.memmove.p0.p0.i64", "declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1 immarg)");
    EV(L, "call void @llvm.memmove.p0.p0.i64(ptr align 1 %s, ptr align 1 %s, i64 %llu, i1 false)", dst, src, (unsigned long long)n);
}
static void ll_memzero(LL *L, const char *dst, u64 n) {
    EV(L, "call void @llvm.memset.p0.i64(ptr align 1 %s, i8 0, i64 %llu, i1 false)", dst, (unsigned long long)n);
}
// An aggregate value (an LLVM operand) of a memory type, copied to memory.
static const char *ll_to_mem(LL *L, const char *x, TypeId t) {
    const char *m = ll_mem_new(L, t);
    if (!strcmp(x, "zeroinitializer") || !strcmp(x, "poison") || !strcmp(x, "undef")) ll_memzero(L, m, type_size(L->c, t));
    else mem_store(L, m, x, t);
    return m;
}
// Byte offset of member i of an aggregate (memory layout).
static u64 ll_member_off(LL *L, TypeId agg, u32 i) {
    const Type *ty = type_get(L->t, agg);
    switch ((TypeKind)ty->kind) {
    case TY_STRUCT: case TY_RESOURCES: type_size(L->c, agg); return L->c->syms[ty->decl]->fields[i].offset;
    case TY_TUPLE: return tuple_offset(L->c, agg, i);
    case TY_ARRAY: case TY_VECTOR: return type_size(L->c, ty->elem) * i;
    default: return 0;
    }
}

// The LLVM operand for IR value v: varying (broadcast if it is uniform) or uniform.
static const char *lval(LL *L, IrValue v, bool want_varying) {
    if (v && v == L->allon && want_varying) return "splat (i1 true)";
    IrInst *in = &L->f->insts[v];
    bool is_v = lvy(L, v);
    const char *base;
    switch (in->op) {
    case IR_CONST: {
        const char *lit = lit_of(L, in->type, L->f->consts[in->imm]);
        if (!want_varying) return lit;
        if (!strcmp(lit, "zeroinitializer") || !strcmp(lit, "null") || !strcmp(lit, "false")) return "zeroinitializer";
        return ls(L, "splat (%s %s)", ll_ty(L, in->type, false), lit);
    }
    case IR_UNDEF: return "zeroinitializer";
    case IR_LANE_COUNT: return want_varying ? ls(L, "splat (i32 %u)", NL) : ls(L, "%u", NL);
    case IR_LANE_ID: return ll_lane_ids(L);
    case IR_PARAM: base = ls(L, "%%a%u", in->imm); break;
    case IR_ENTRY_MASK:
        if (L->f->kind == FK_FN) return want_varying ? "splat (i1 true)" : "true";
        base = "%mask";
        break;
    default:
        base = L->vname[v];
        if (!base) { ll_fail(L, in->node, "internal: %%%u is used before it is defined", v); return "poison"; }
        break;
    }
    if (ll_mem(L, v)) {
        // A memory value used as a whole: loaded (instructions that can, use lval_mem).
        const char *x = mem_load(L, base, in->type);
        return want_varying ? ll_bcast(L, x, in->type) : x;
    }
    if (is_v && want_varying && ll_wide(L, v)) return ll_w2b(L, base);
    if (!want_varying || is_v) {
        if (want_varying != is_v && !want_varying) {   // a varying value where a uniform one is expected
            ll_fail(L, in->node, "a varying value used as uniform");
        }
        return base;
    }
    if (L->bc_block[v] == L->epoch) return L->bc[v];
    const char *b = ll_bcast(L, base, in->type);
    L->bc[v] = b;
    L->bc_block[v] = L->epoch;
    return b;
}

static const char *ll_mask(LL *L, IrValue c) { return c ? lval(L, c, true) : "splat (i1 true)"; }

// A bool IR value as a wide mask (varying, or a uniform one broadcast).
static const char *lval_w(LL *L, IrValue v) {
    if (v && v == L->allon) return "splat (i32 -1)";
    IrInst *in = &L->f->insts[v];
    if (!lvy(L, v)) {
        const char *x = lval(L, v, false);
        if (!strcmp(x, "true")) return "splat (i32 -1)";
        if (!strcmp(x, "false") || !strcmp(x, "zeroinitializer")) return "zeroinitializer";
        x = E(L, "select i1 %s, i32 -1, i32 0", x);
        return E(L, "shufflevector <8 x i32> %s, <8 x i32> poison, <8 x i32> zeroinitializer",
                 E(L, "insertelement <8 x i32> poison, i32 %s, i64 0", x));
    }
    if (in->op == IR_ENTRY_MASK) return "%mask";
    if (in->op == IR_PARAM) return ls(L, "%%a%u", in->imm);
    if (!L->vname[v]) { ll_fail(L, in->node, "internal: %%%u is used before it is defined", v); return "zeroinitializer"; }
    return L->vname[v];
}
static const char *ll_mask_w(LL *L, IrValue c) { return c ? lval_w(L, c) : "splat (i32 -1)"; }

// A wide mask's lanes as bits (movmsk): i32.
static const char *ll_bits_w(LL *L, const char *w) {
    ll_declare(L, "@llvm.x86.avx.movmsk.ps.256", "declare i32 @llvm.x86.avx.movmsk.ps.256(<8 x float>)");
    return E(L, "call i32 @llvm.x86.avx.movmsk.ps.256(<8 x float> %s)", E(L, "bitcast <8 x i32> %s to <8 x float>", w));
}
// Lanes where the wide mask is on take x, the others y (blendv for 32-bit lanes).
static const char *ll_blend_w(LL *L, const char *w, const char *x, const char *y, const char *vt) {
    if (!strcmp(vt, "<8 x float>") || !strcmp(vt, "<8 x i32>")) {
        ll_declare(L, "@llvm.x86.avx.blendv.ps.256", "declare <8 x float> @llvm.x86.avx.blendv.ps.256(<8 x float>, <8 x float>, <8 x float>)");
        bool f = !strcmp(vt, "<8 x float>");
        const char *xf = f ? x : E(L, "bitcast <8 x i32> %s to <8 x float>", x), *yf = f ? y : E(L, "bitcast <8 x i32> %s to <8 x float>", y);
        const char *r = E(L, "call <8 x float> @llvm.x86.avx.blendv.ps.256(<8 x float> %s, <8 x float> %s, <8 x float> %s)", yf, xf,
                          E(L, "bitcast <8 x i32> %s to <8 x float>", w));
        return f ? r : E(L, "bitcast <8 x float> %s to <8 x i32>", r);
    }
    return E(L, "select <8 x i1> %s, %s %s, %s %s", ll_w2b(L, w), vt, x, vt, y);
}

// A uniform value of a memory type as a pointer to it.
static const char *lval_mem(LL *L, IrValue v) {
    IrInst *in = &L->f->insts[v];
    if (ll_mem(L, v)) return in->op == IR_PARAM ? ls(L, "%%a%u", in->imm) : L->vname[v];
    return ll_to_mem(L, lval(L, v, false), in->type);
}

// The mask's lanes as bits: i8.
static const char *ll_mask_bits(LL *L, const char *mask) { return E(L, "bitcast <%u x i1> %s to i8", NL, mask); }

static const char *ll_any(LL *L, const char *mask) {
    if (!strcmp(mask, "splat (i1 true)")) return "true";
    return E(L, "icmp ne i8 %s, 0", ll_mask_bits(L, mask));
}

// ---------------------------------------------------------------------------
// Element access: vectors and matrices element by element (flat, column-major)

static u32 ecount(LL *L, TypeId id) {
    const Type *ty = type_get(L->t, id);
    if (ty->kind == TY_VECTOR) return (u32)ty->count;
    if (ty->kind == TY_MATRIX) return (u32)ty->count * ty->bits;
    return 1;
}

static TypeId eelem(LL *L, TypeId id) {
    TypeKind k = type_kind(L->t, id);
    return (k == TY_VECTOR || k == TY_MATRIX) ? type_get(L->t, id)->elem : id;
}

static const char *eidx(LL *L, TypeId id, u32 e) {
    const Type *ty = type_get(L->t, id);
    if (ty->kind == TY_MATRIX) return ls(L, ", %u, %u", e / ty->bits, e % ty->bits);
    return ls(L, ", %u", e);
}

static const char *eget(LL *L, const char *x, TypeId id, bool v, u32 e) {
    TypeKind k = type_kind(L->t, id);
    if (k != TY_VECTOR && k != TY_MATRIX) return x;
    return E(L, "extractvalue %s %s%s", ll_ty(L, id, v), x, eidx(L, id, e));
}

static const char *eset(LL *L, const char *agg, TypeId id, bool v, u32 e, const char *x) {
    TypeKind k = type_kind(L->t, id);
    if (k != TY_VECTOR && k != TY_MATRIX) return x;
    return E(L, "insertvalue %s %s, %s %s%s", ll_ty(L, id, v), agg, ll_ty(L, eelem(L, id), v), x, eidx(L, id, e));
}

// ---------------------------------------------------------------------------
// Scalars: conversions through i64

static const char *to_i64(LL *L, const char *x, LSc s, bool v) {
    const char *it = v ? lvt(L, "i64") : "i64";
    const char *st = sc_tyv(L, s, v);
    if (s.k == LK_PTR) return E(L, "ptrtoint %s %s to %s", st, x, it);
    if (s.k == LK_BOOL) return E(L, "zext %s %s to %s", st, x, it);
    if (s.bits == 64) return x;
    return E(L, "%s %s %s to %s", s.sg ? "sext" : "zext", st, x, it);
}

static const char *from_i64(LL *L, const char *x, LSc s, bool v) {
    const char *it = v ? lvt(L, "i64") : "i64";
    const char *st = sc_tyv(L, s, v);
    if (s.k == LK_PTR) return E(L, "inttoptr %s %s to %s", it, x, st);
    if (s.k == LK_BOOL) return E(L, "icmp ne %s %s, zeroinitializer", it, x);
    if (s.bits == 64) return x;
    return E(L, "trunc %s %s to %s", it, x, st);
}

// An integer (or bool) of one width as another: sign- or zero-extended, or truncated.
static const char *int_resize(LL *L, const char *x, LSc from, LSc to, bool v) {
    if (from.k == LK_BOOL && to.k == LK_BOOL) return x;
    if (to.k == LK_BOOL) return E(L, "icmp ne %s %s, zeroinitializer", sc_tyv(L, from, v), x);
    u32 fb = from.k == LK_BOOL ? 1 : from.bits, tb = to.bits;
    if (fb == tb) return x;
    if (fb > tb) return E(L, "trunc %s %s to %s", sc_tyv(L, from, v), x, sc_tyv(L, to, v));
    return E(L, "%s %s %s to %s", from.sg && from.k != LK_BOOL ? "sext" : "zext", sc_tyv(L, from, v), x, sc_tyv(L, to, v));
}

static const char *splat_lit(LL *L, LSc s, bool v, const char *lit) {
    if (!v) return lit;
    return ls(L, "splat (%s %s)", sc_ty(L, s), lit);
}

static const char *int_lit(LL *L, LSc s, bool v, i64 x) { return splat_lit(L, s, v, ls(L, "%lld", (long long)x)); }

static i64 imin_of(LSc s) { return s.sg ? (s.bits >= 64 ? INT64_MIN : -(i64)(1ull << (s.bits - 1))) : 0; }
static i64 imax_of(LSc s) { return s.sg ? (s.bits >= 64 ? INT64_MAX : (i64)((1ull << (s.bits - 1)) - 1)) : (i64)(s.bits >= 64 ? UINT64_MAX : (1ull << s.bits) - 1); }

static const char *intr_suffix(LL *L, LSc s, bool v) {
    const char *base = s.k == LK_FLOAT ? (s.bits == 64 ? "f64" : "f32") : ls(L, "i%u", s.bits);
    return v ? ls(L, "v%u%s", NL, base) : base;
}

// Calls an LLVM intrinsic over one scalar type: name.suffix(args...).
static const char *intr(LL *L, const char *name, LSc s, bool v, const char *args) {
    const char *t = sc_tyv(L, s, v);
    const char *full = ls(L, "@llvm.%s.%s", name, intr_suffix(L, s, v));
    // The declaration: every operand of type t (args is "T a, T b"); immarg i1 for ctlz and cttz.
    u32 nargs = 1;
    for (const char *p = args; *p; p++) nargs += *p == ',';
    LBuf d = { 0 };
    lb_printf(&d, "declare %s %s(", t, full);
    bool zp = !strcmp(name, "ctlz") || !strcmp(name, "cttz") || !strcmp(name, "abs");
    for (u32 i = 0; i < nargs; i++) lb_printf(&d, "%s%s", i ? ", " : "", zp && i == nargs - 1 ? "i1 immarg" : t);
    lb_put(&d, ")");
    ll_declare(L, full, ls(L, "%s", d.p));
    free(d.p);
    return E(L, "call %s %s(%s)", t, full, args);
}

// The interpreter's binary operation on scalars (or a lane vector of them).
static const char *ll_binop(LL *L, u8 op, LSc s, LSc sb, bool v, const char *x, const char *y) {
    const char *t = sc_tyv(L, s, v);
    if (s.k == LK_FLOAT) {
        switch (op) {
        case IR_ADD: return E(L, "fadd %s %s, %s", t, x, y);
        case IR_SUB: return E(L, "fsub %s %s, %s", t, x, y);
        case IR_MUL: return E(L, "fmul %s %s, %s", t, x, y);
        case IR_DIV: return E(L, "fdiv %s %s, %s", t, x, y);
        case IR_REM: return E(L, "frem %s %s, %s", t, x, y);
        case IR_EQ: return E(L, "fcmp oeq %s %s, %s", t, x, y);
        case IR_NE: return E(L, "fcmp une %s %s, %s", t, x, y);
        case IR_LT: return E(L, "fcmp olt %s %s, %s", t, x, y);
        case IR_LE: return E(L, "fcmp ole %s %s, %s", t, x, y);
        case IR_GT: return E(L, "fcmp ogt %s %s, %s", t, x, y);
        case IR_GE: return E(L, "fcmp oge %s %s, %s", t, x, y);
        }
        ll_fail(L, 0, "this float operation");
        return x;
    }
    if (s.k == LK_BOOL) {
        switch (op) {
        case IR_AND: return E(L, "and %s %s, %s", t, x, y);
        case IR_OR: return E(L, "or %s %s, %s", t, x, y);
        case IR_XOR: case IR_NE: return E(L, "xor %s %s, %s", t, x, y);
        case IR_EQ: return E(L, "icmp eq %s %s, %s", t, x, y);
        }
        return splat_lit(L, s, v, "false");
    }
    if (s.k == LK_PTR) {   // pointer comparisons
        switch (op) {
        case IR_EQ: return E(L, "icmp eq %s %s, %s", t, x, y);
        case IR_NE: return E(L, "icmp ne %s %s, %s", t, x, y);
        case IR_LT: return E(L, "icmp ult %s %s, %s", t, x, y);
        case IR_LE: return E(L, "icmp ule %s %s, %s", t, x, y);
        case IR_GT: return E(L, "icmp ugt %s %s, %s", t, x, y);
        case IR_GE: return E(L, "icmp uge %s %s, %s", t, x, y);
        }
        ll_fail(L, 0, "this pointer operation");
        return x;
    }
    bool sg = s.sg;
    switch (op) {
    case IR_ADD: return E(L, "add %s %s, %s", t, x, y);
    case IR_SUB: return E(L, "sub %s %s, %s", t, x, y);
    case IR_MUL: return E(L, "mul %s %s, %s", t, x, y);
    case IR_AND: return E(L, "and %s %s, %s", t, x, y);
    case IR_OR: return E(L, "or %s %s, %s", t, x, y);
    case IR_XOR: return E(L, "xor %s %s, %s", t, x, y);
    case IR_EQ: return E(L, "icmp eq %s %s, %s", t, x, y);
    case IR_NE: return E(L, "icmp ne %s %s, %s", t, x, y);
    case IR_LT: return E(L, "icmp %s %s %s, %s", sg ? "slt" : "ult", t, x, y);
    case IR_LE: return E(L, "icmp %s %s %s, %s", sg ? "sle" : "ule", t, x, y);
    case IR_GT: return E(L, "icmp %s %s %s, %s", sg ? "sgt" : "ugt", t, x, y);
    case IR_GE: return E(L, "icmp %s %s %s, %s", sg ? "sge" : "uge", t, x, y);
    case IR_DIV: case IR_REM: {
        // x / 0 is 0 and x % 0 is x; signed x / -1 is -x (MIN stays MIN) and x % -1 is 0.
        const char *zero = int_lit(L, s, v, 0), *one = int_lit(L, s, v, 1);
        const char *bt = v ? lvt(L, "i1") : "i1";
        const char *is0 = E(L, "icmp eq %s %s, %s", t, y, zero);
        const char *bad = is0, *isn1 = NULL;
        if (sg) {
            isn1 = E(L, "icmp eq %s %s, %s", t, y, int_lit(L, s, v, -1));
            bad = E(L, "or %s %s, %s", bt, is0, isn1);
        }
        const char *d = E(L, "select %s %s, %s %s, %s %s", bt, bad, t, one, t, y);
        if (op == IR_DIV) {
            const char *q = E(L, "%s %s %s, %s", sg ? "sdiv" : "udiv", t, x, d);
            if (sg) q = E(L, "select %s %s, %s %s, %s %s", bt, isn1, t, E(L, "sub %s %s, %s", t, zero, x), t, q);
            return E(L, "select %s %s, %s %s, %s %s", bt, is0, t, zero, t, q);
        }
        const char *r = E(L, "%s %s %s, %s", sg ? "srem" : "urem", t, x, d);   // % 1 and % -1 are 0
        return E(L, "select %s %s, %s %s, %s %s", bt, is0, t, x, t, r);
    }
    case IR_SAT_ADD: return intr(L, sg ? "sadd.sat" : "uadd.sat", s, v, ls(L, "%s %s, %s %s", t, x, t, y));
    case IR_SAT_SUB: return intr(L, sg ? "ssub.sat" : "usub.sat", s, v, ls(L, "%s %s, %s %s", t, x, t, y));
    case IR_SAT_MUL: {
        const char *full = ls(L, "@llvm.%s.%s", sg ? "smul.fix.sat" : "umul.fix.sat", intr_suffix(L, s, v));
        ll_declare(L, full, ls(L, "declare %s %s(%s, %s, i32 immarg)", t, full, t, t));
        return E(L, "call %s %s(%s %s, %s %s, i32 0)", t, full, t, x, t, y);
    }
    case IR_SHL: case IR_SHR: {
        // A shift by the width or more (or by a negative amount) gives 0, or the sign for signed >>.
        const char *it = v ? lvt(L, "i64") : "i64", *bt = v ? lvt(L, "i1") : "i1";
        const char *amt64 = to_i64(L, y, sb, v);
        const char *big = E(L, "icmp uge %s %s, %s", it, amt64, splat_lit(L, (LSc){ LK_INT, 0, 64 }, v, ls(L, "%u", s.bits)));
        const char *amt = E(L, "select %s %s, %s zeroinitializer, %s %s", bt, big, it, it, amt64);
        amt = from_i64(L, amt, s, v);
        if (op == IR_SHL) {
            const char *r = E(L, "shl %s %s, %s", t, x, amt);
            return E(L, "select %s %s, %s zeroinitializer, %s %s", bt, big, t, t, r);
        }
        if (sg) {
            const char *full = E(L, "select %s %s, %s %s, %s %s", bt, big, t, int_lit(L, s, v, s.bits - 1), t, amt);
            return E(L, "ashr %s %s, %s", t, x, full);
        }
        const char *r = E(L, "lshr %s %s, %s", t, x, amt);
        return E(L, "select %s %s, %s zeroinitializer, %s %s", bt, big, t, t, r);
    }
    }
    ll_fail(L, 0, "integer operation %s", ir_op_names[op]);
    return x;
}

// Converts one scalar as the interpreter's convert_scalar_value does.
static const char *ll_convert(LL *L, const char *x, LSc fs, LSc ts, u32 mode, bool v) {
    const char *ft = sc_tyv(L, fs, v), *tt = sc_tyv(L, ts, v);
    if (ts.k == LK_FLOAT) {
        if (fs.k == LK_FLOAT) {
            if (fs.bits == ts.bits) return x;
            return E(L, "%s %s %s to %s", fs.bits < ts.bits ? "fpext" : "fptrunc", ft, x, tt);
        }
        if (fs.k == LK_BOOL) return E(L, "uitofp %s %s to %s", ft, x, tt);
        if (fs.k == LK_PTR) { x = to_i64(L, x, fs, v); fs = (LSc){ LK_INT, 0, 64 }; ft = sc_tyv(L, fs, v); }
        // Through f64, as the interpreter: an integer wider than 53 bits is rounded twice.
        if (ts.bits == 32 && fs.bits > 53) {
            const char *d = E(L, "%s %s %s to %s", fs.sg ? "sitofp" : "uitofp", ft, x, v ? lvt(L, "double") : "double");
            return E(L, "fptrunc %s %s to %s", v ? lvt(L, "double") : "double", d, tt);
        }
        return E(L, "%s %s %s to %s", fs.sg ? "sitofp" : "uitofp", ft, x, tt);
    }
    if (ts.k == LK_BOOL) {
        if (fs.k == LK_FLOAT) return E(L, "fcmp une %s %s, zeroinitializer", ft, x);
        if (fs.k == LK_BOOL) return x;
        return E(L, "icmp ne %s %s, zeroinitializer", ft, x);
    }
    if (ts.k == LK_PTR) {
        if (fs.k == LK_PTR) return x;
        return from_i64(L, to_i64(L, x, fs, v), ts, v);
    }
    if (fs.k == LK_FLOAT) {   // saturating; NaN gives 0
        const char *name = ts.sg ? "fptosi.sat" : "fptoui.sat";
        const char *full = ls(L, "@llvm.%s.%s.%s", name, intr_suffix(L, ts, v), intr_suffix(L, fs, v));
        ll_declare(L, full, ls(L, "declare %s %s(%s)", tt, full, ft));
        return E(L, "call %s %s(%s %s)", tt, full, ft, x);
    }
    if (fs.k == LK_PTR) { x = to_i64(L, x, fs, v); fs = (LSc){ LK_INT, 0, 64 }; }
    if (mode != CONV_SAT || fs.k == LK_BOOL) return int_resize(L, x, fs, ts, v);
    // Saturating integer conversion, in i64 as the interpreter.
    const char *it = v ? lvt(L, "i64") : "i64", *bt = v ? lvt(L, "i1") : "i1";
    LSc s64 = { LK_INT, fs.sg, 64 };
    const char *w = to_i64(L, x, fs, v);
    const char *r;
    if (ts.sg) {
        const char *lo = int_lit(L, s64, v, imin_of(ts)), *hi = int_lit(L, s64, v, imax_of(ts));
        const char *c_lo = E(L, "icmp slt %s %s, %s", it, w, lo);
        const char *c_hi = E(L, "icmp sgt %s %s, %s", it, w, hi);
        if (!fs.sg) c_hi = E(L, "icmp ugt %s %s, %s", it, w, hi), c_lo = splat_lit(L, (LSc){ LK_BOOL, 0, 1 }, v, "false");
        r = E(L, "select %s %s, %s %s, %s %s", bt, c_lo, it, lo, it, w);
        r = E(L, "select %s %s, %s %s, %s %s", bt, c_hi, it, hi, it, r);
    } else {
        const char *hi = int_lit(L, s64, v, imax_of(ts));
        const char *c_hi = E(L, "icmp ugt %s %s, %s", it, w, hi);
        r = E(L, "select %s %s, %s %s, %s %s", bt, c_hi, it, hi, it, w);
        if (fs.sg) {
            const char *neg = E(L, "icmp slt %s %s, zeroinitializer", it, w);
            r = E(L, "select %s %s, %s zeroinitializer, %s %s", bt, neg, it, it, r);
        }
    }
    return from_i64(L, r, ts, v);
}

// A select of whole values; a varying condition selects leaf by leaf.
static const char *ll_select(LL *L, const char *cond, bool cond_v, const char *x, const char *y, TypeId type, bool v) {
    const char *ty = ll_ty(L, type, v);
    if (!cond_v || ll_scalar(L, type)) return E(L, "select %s %s, %s %s, %s %s", cond_v ? lvt(L, "i1") : "i1", cond, ty, x, ty, y);
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a varying select of this type"); return x; }
    const char *r = "zeroinitializer";
    for (u32 i = 0; i < lv->n; i++) {
        const char *path = ll_path(L, &lv->l[i]);
        const char *lt = ll_ty(L, lv->l[i].t, true);
        const char *a = E(L, "extractvalue %s %s%s", ty, x, path);
        const char *b = E(L, "extractvalue %s %s%s", ty, y, path);
        const char *s = E(L, "select %s %s, %s %s, %s %s", lvt(L, "i1"), cond, lt, a, lt, b);
        r = E(L, "insertvalue %s %s, %s %s%s", ty, r, lt, s, path);
    }
    return r;
}

// ---------------------------------------------------------------------------
// Memory

static const char *mem_ty(LL *L, LSc s) {
    if (s.k == LK_BOOL) return "i8";
    if (s.k == LK_INT) return ls(L, "i%u", 8 * mem_bytes(s));
    return sc_ty(L, s);
}

static const char *leaf_from_mem(LL *L, const char *x, LSc s, bool v) {
    if (s.k == LK_BOOL) return E(L, "icmp ne %s %s, zeroinitializer", v ? lvt(L, "i8") : "i8", x);
    if (s.k == LK_INT && s.bits != 8 * mem_bytes(s))
        return E(L, "trunc %s %s to %s", v ? lvt(L, mem_ty(L, s)) : mem_ty(L, s), x, sc_tyv(L, s, v));
    return x;
}

static const char *leaf_to_mem(LL *L, const char *x, LSc s, bool v) {
    if (s.k == LK_BOOL) return E(L, "zext %s %s to %s", sc_tyv(L, s, v), x, v ? lvt(L, "i8") : "i8");
    if (s.k == LK_INT && s.bits != 8 * mem_bytes(s))
        return E(L, "%s %s %s to %s", s.sg ? "sext" : "zext", sc_tyv(L, s, v), x, v ? lvt(L, mem_ty(L, s)) : mem_ty(L, s));
    return x;
}

static const char *ll_gep(LL *L, const char *p, u64 off) {
    if (!off) return p;
    return E(L, "getelementptr i8, ptr %s, i64 %llu", p, (unsigned long long)off);
}

// A uniform value of the type from memory at p.
static const char *mem_load(LL *L, const char *p, TypeId type) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "loading a value of this type"); return "zeroinitializer"; }
    const char *ty = ll_ty(L, type, false);
    if (lv->plain) return E(L, "load %s, ptr %s, align 1", ty, p);
    if (ll_scalar(L, type)) {
        LSc s = lsc(L, type);
        return leaf_from_mem(L, E(L, "load %s, ptr %s, align 1", mem_ty(L, s), p), s, false);
    }
    const char *r = "zeroinitializer";
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        const char *x = leaf_from_mem(L, E(L, "load %s, ptr %s, align 1", mem_ty(L, s), ll_gep(L, p, lv->l[i].off)), s, false);
        r = E(L, "insertvalue %s %s, %s %s%s", ty, r, sc_ty(L, s), x, ll_path(L, &lv->l[i]));
    }
    return r;
}

static void mem_store(LL *L, const char *p, const char *x, TypeId type) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "storing a value of this type"); return; }
    const char *ty = ll_ty(L, type, false);
    if (lv->plain) { EV(L, "store %s %s, ptr %s, align 1", ty, x, p); return; }
    if (ll_scalar(L, type)) {
        LSc s = lsc(L, type);
        EV(L, "store %s %s, ptr %s, align 1", mem_ty(L, s), leaf_to_mem(L, x, s, false), p);
        return;
    }
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        const char *e = E(L, "extractvalue %s %s%s", ty, x, ll_path(L, &lv->l[i]));
        EV(L, "store %s %s, ptr %s, align 1", mem_ty(L, s), leaf_to_mem(L, e, s, false), ll_gep(L, p, lv->l[i].off));
    }
}

static const char *masked_name(LL *L, const char *kind, const char *mt) {
    // mt: the memory element type (i32, float, ptr, ...)
    const char *suffix = !strcmp(mt, "float") ? "f32" : !strcmp(mt, "double") ? "f64" : !strcmp(mt, "ptr") ? "p0" : mt;
    const char *vmt = lvt(L, mt);
    if (!strcmp(kind, "gather")) {
        const char *n = ls(L, "@llvm.masked.gather.v%u%s.v%up0", NL, suffix, NL);
        ll_declare(L, n, ls(L, "declare %s %s(<%u x ptr>, i32 immarg, <%u x i1>, %s)", vmt, n, NL, NL, vmt));
        return n;
    }
    if (!strcmp(kind, "scatter")) {
        const char *n = ls(L, "@llvm.masked.scatter.v%u%s.v%up0", NL, suffix, NL);
        ll_declare(L, n, ls(L, "declare void %s(%s, <%u x ptr>, i32 immarg, <%u x i1>)", n, vmt, NL, NL));
        return n;
    }
    if (!strcmp(kind, "load")) {
        const char *n = ls(L, "@llvm.masked.load.v%u%s.p0", NL, suffix);
        ll_declare(L, n, ls(L, "declare %s %s(ptr, i32 immarg, <%u x i1>, %s)", vmt, n, NL, vmt));
        return n;
    }
    const char *n = ls(L, "@llvm.masked.store.v%u%s.p0", NL, suffix);
    ll_declare(L, n, ls(L, "declare void %s(%s, ptr, i32 immarg, <%u x i1>)", n, vmt, NL));
    return n;
}

// A varying load: each lane from its own address (addresses: <8 x ptr>), lanes off read 0.
static const char *ll_first_lane(LL *L, const char *bits_vec);

// Lane 0's address of a contiguous access, from the first lane on: an inactive lane's
// address can be anything (an index that wrapped), so lane 0's own is not used.
static const char *ll_contiguous_base(LL *L, const char *ptrs, const char *mask, u32 size) {
    if (!strcmp(mask, "splat (i1 true)")) return E(L, "extractelement <%u x ptr> %s, i64 0", NL, ptrs);
    const char *k = E(L, "and i32 %s, %u", ll_first_lane(L, mask), NL - 1);
    const char *p = E(L, "extractelement <%u x ptr> %s, i32 %s", NL, ptrs, k);
    const char *back = E(L, "mul i64 %s, -%u", E(L, "zext i32 %s to i64", k), size);
    return E(L, "getelementptr i8, ptr %s, i64 %s", p, back);
}

// Consecutive lanes at base under a mask: when every lane is on (most gangs), a plain vector
// load or store, as the x86 backend does: masked moves are slow (on AMD CPUs, masked stores
// very much so).
static const char *ll_dense_load(LL *L, const char *base, const char *mask, const char *mt, u32 al) {
    const char *vt = lvt(L, mt);
    if (!strcmp(mask, "splat (i1 true)")) return E(L, "load %s, ptr %s, align %u", vt, base, al);
    const char *all = E(L, "icmp eq i8 %s, -1", ll_mask_bits(L, mask));
    const char *yes = ll_label(L), *no = ll_label(L), *done = ll_label(L);
    EV(L, "br i1 %s, label %%%s, label %%%s, !prof !6", all, yes, no);
    ll_place(L, yes);
    const char *a = E(L, "load %s, ptr %s, align %u", vt, base, al);
    EV(L, "br label %%%s", done);
    ll_place(L, no);
    const char *b = E(L, "call %s %s(ptr %s, i32 %u, <%u x i1> %s, %s zeroinitializer)", vt, masked_name(L, "load", mt), base, al, NL, mask, vt);
    EV(L, "br label %%%s", done);
    ll_place(L, done);
    return E(L, "phi %s [ %s, %%%s ], [ %s, %%%s ]", vt, a, yes, b, no);
}

static void ll_dense_store(LL *L, const char *base, const char *mask, const char *mt, u32 al, const char *x) {
    const char *vt = lvt(L, mt);
    if (!strcmp(mask, "splat (i1 true)")) { EV(L, "store %s %s, ptr %s, align %u", vt, x, base, al); return; }
    const char *all = E(L, "icmp eq i8 %s, -1", ll_mask_bits(L, mask));
    const char *yes = ll_label(L), *no = ll_label(L), *done = ll_label(L);
    EV(L, "br i1 %s, label %%%s, label %%%s, !prof !6", all, yes, no);
    ll_place(L, yes);
    EV(L, "store %s %s, ptr %s, align %u", vt, x, base, al);
    EV(L, "br label %%%s", done);
    ll_place(L, no);
    EV(L, "call void %s(%s %s, ptr %s, i32 %u, <%u x i1> %s)", masked_name(L, "store", mt), vt, x, base, al, NL, mask);
    EV(L, "br label %%%s", done);
    ll_place(L, done);
}

static const char *mem_gather_at(LL *L, const char *ptrs, const char *mask, TypeId type, bool contiguous, const char *at);
static const char *mem_gather(LL *L, const char *ptrs, const char *mask, TypeId type, bool contiguous) {
    return mem_gather_at(L, ptrs, mask, type, contiguous, NULL);
}

static const char *mem_gather_at(LL *L, const char *ptrs, const char *mask, TypeId type, bool contiguous, const char *at) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a varying load of this type"); return "zeroinitializer"; }
    const char *vty = ll_ty(L, type, true);
    const char *r = "zeroinitializer";
    bool scalar = ll_scalar(L, type);
    const char *base = at ? at : contiguous && scalar ? ll_contiguous_base(L, ptrs, mask, mem_bytes(lsc(L, type))) : NULL;
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        const char *mt = mem_ty(L, s);
        u32 al = mem_bytes(s);
        const char *x;
        if (base) {
            x = ll_dense_load(L, base, mask, mt, al);
        } else {
            const char *p = lv->l[i].off ? E(L, "getelementptr i8, <%u x ptr> %s, i64 %u", NL, ptrs, lv->l[i].off) : ptrs;
            x = E(L, "call %s %s(<%u x ptr> %s, i32 %u, <%u x i1> %s, %s zeroinitializer)", lvt(L, mt), masked_name(L, "gather", mt), NL,
                  p, al, NL, mask, lvt(L, mt));
        }
        x = leaf_from_mem(L, x, s, true);
        if (scalar) return x;
        r = E(L, "insertvalue %s %s, %s %s%s", vty, r, lvt(L, sc_ty(L, s)), x, ll_path(L, &lv->l[i]));
    }
    return r;
}

// A varying store: lanes in order, so the last lane wins where addresses meet.
static void mem_scatter_at(LL *L, const char *ptrs, const char *x, const char *mask, TypeId type, bool contiguous, const char *at);
static void mem_scatter(LL *L, const char *ptrs, const char *x, const char *mask, TypeId type, bool contiguous) {
    mem_scatter_at(L, ptrs, x, mask, type, contiguous, NULL);
}

static void mem_scatter_at(LL *L, const char *ptrs, const char *x, const char *mask, TypeId type, bool contiguous, const char *at) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a varying store of this type"); return; }
    const char *vty = ll_ty(L, type, true);
    bool scalar = ll_scalar(L, type);
    const char *base = at ? at : contiguous && scalar ? ll_contiguous_base(L, ptrs, mask, mem_bytes(lsc(L, type))) : NULL;
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        const char *mt = mem_ty(L, s);
        u32 al = mem_bytes(s);
        const char *e = scalar ? x : E(L, "extractvalue %s %s%s", vty, x, ll_path(L, &lv->l[i]));
        e = leaf_to_mem(L, e, s, true);
        if (base) {
            ll_dense_store(L, base, mask, mt, al, e);
        } else {
            const char *p = lv->l[i].off ? E(L, "getelementptr i8, <%u x ptr> %s, i64 %u", NL, ptrs, lv->l[i].off) : ptrs;
            EV(L, "call void %s(%s %s, <%u x ptr> %s, i32 %u, <%u x i1> %s)", masked_name(L, "scatter", mt), lvt(L, mt), e, NL, p, al,
               NL, mask);
        }
    }
}


// ---------------------------------------------------------------------------
// Slot layout (native.c): how function values (LaneFn) take arguments and give
// results: leaf after leaf, 4 bytes (8 for 64-bit integers, f64 and pointers);
// integers extended from their width, bools 0 or -1. A memory value (ll_big) is passed
// by pointer, and returned in memory layout.

static u32 slot_bytes(LSc s) { return s.k == LK_PTR || (s.k != LK_BOOL && s.bits > 32) ? 8 : 4; }

static u32 ll_slot_size(LL *L, TypeId t) {
    LLeaves *lv = ll_leaves(L, t);
    u32 n = 0;
    for (u32 i = 0; i < lv->n; i++) n += slot_bytes(lsc(L, lv->l[i].t));
    return n;
}

static u32 ll_arg_size(LL *L, TypeId t) { return ll_big(L, t) ? 8 : ll_slot_size(L, t); }

static void ll_slot_store(LL *L, const char *p, const char *x, TypeId type) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a value of this type through a function value"); return; }
    bool scalar = ll_scalar(L, type);
    u32 off = 0;
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        const char *e = scalar ? x : E(L, "extractvalue %s %s%s", ll_ty(L, type, false), x, ll_path(L, &lv->l[i]));
        u32 sb = slot_bytes(s);
        const char *q = ll_gep(L, p, off);
        if (s.k == LK_FLOAT || s.k == LK_PTR) EV(L, "store %s %s, ptr %s, align 4", sc_ty(L, s), e, q);
        else if (s.k == LK_BOOL) EV(L, "store i32 %s, ptr %s, align 4", E(L, "sext i1 %s to i32", e), q);
        else EV(L, "store i%u %s, ptr %s, align 4", 8 * sb, int_resize(L, e, s, (LSc){ LK_INT, s.sg, (u16)(8 * sb) }, false), q);
        off += sb;
    }
}

static const char *ll_slot_load(LL *L, const char *p, TypeId type) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a value of this type through a function value"); return "zeroinitializer"; }
    bool scalar = ll_scalar(L, type);
    u32 off = 0;
    const char *r = "zeroinitializer";
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        u32 sb = slot_bytes(s);
        const char *q = ll_gep(L, p, off), *x;
        if (s.k == LK_FLOAT || s.k == LK_PTR) x = E(L, "load %s, ptr %s, align 4", sc_ty(L, s), q);
        else if (s.k == LK_BOOL) x = E(L, "icmp ne i32 %s, 0", E(L, "load i32, ptr %s, align 4", q));
        else x = int_resize(L, E(L, "load i%u, ptr %s, align 4", 8 * sb, q), (LSc){ LK_INT, s.sg, (u16)(8 * sb) }, s, false);
        off += sb;
        if (scalar) return x;
        r = E(L, "insertvalue %s %s, %s %s%s", ll_ty(L, type, false), r, sc_ty(L, s), x, ll_path(L, &lv->l[i]));
    }
    return r;
}

static const char *ll_mask(LL *L, IrValue c);

// ---------------------------------------------------------------------------
// Failures: recorded in the context, then the function returns.

static const char *ll_ctx_field(LL *L, i32 off) { return ll_gep(L, "%ctx", (u64)off); }

static const char *ll_zero_ret(LL *L) {
    IrFunc *f = L->f;
    if (!f->ret || f->ret == L->t->t_void || ll_ret_mem(L, f)) return "void";
    return ls(L, "%s zeroinitializer", ll_vty(L, f->ret, f->kind != FK_FN && f->ret_varying));
}

// Branches to a new failure block when `bad` (i1); returns there, with the failure recorded,
// and goes on in a new block. lane, a, b: i32, i64, i64 operands.
static void ll_fail_if(LL *L, const char *bad, u32 kind, u32 node, const char *lane, const char *a, const char *b) {
    const char *fl = ll_label(L), *ok = ll_label(L);
    EV(L, "br i1 %s, label %%%s, label %%%s, !prof !0", bad, fl, ok);
    ll_place(L, fl);
    L->G->f = L->f;
    u32 at = ng_fail_message(L->G, kind, node);
    if (L->jit) EV(L, "store ptr null, ptr %s, align 8", ll_ctx_field(L, CTX_OFF(fail_where)));   // (the test runner reports by node)
    else EV(L, "store ptr getelementptr (i8, ptr @__lane_strings, i64 %u), ptr %s, align 8", at, ll_ctx_field(L, CTX_OFF(fail_where)));
    EV(L, "store i32 %u, ptr %s, align 4", kind, ll_ctx_field(L, CTX_OFF(failed)));
    EV(L, "store i32 %u, ptr %s, align 4", L->fi, ll_ctx_field(L, CTX_OFF(fail_fn)));
    EV(L, "store i32 %u, ptr %s, align 4", node, ll_ctx_field(L, CTX_OFF(fail_node)));
    EV(L, "store i32 %s, ptr %s, align 4", lane, ll_ctx_field(L, CTX_OFF(fail_lane)));
    if (a) EV(L, "store i64 %s, ptr %s, align 8", a, ll_ctx_field(L, CTX_OFF(fail_a)));
    if (b) EV(L, "store i64 %s, ptr %s, align 8", b, ll_ctx_field(L, CTX_OFF(fail_b)));
    EV(L, "ret %s", ll_zero_ret(L));
    ll_place(L, ok);
}

// After a call or dispatch that can fail: return if the context records a failure.
static void ll_check_failed(LL *L) {
    const char *f = E(L, "load i32, ptr %s, align 4", ll_ctx_field(L, CTX_OFF(failed)));
    const char *bad = E(L, "icmp ne i32 %s, 0", f);
    const char *ok = ll_label(L);
    EV(L, "br i1 %s, label %%fret, label %%%s, !prof !0", bad, ok);
    L->need_fret = true;
    ll_place(L, ok);
}

// The first lane on in a varying i1 (8 when none): i32.
static const char *ll_first_lane(LL *L, const char *bits_vec) {
    const char *b = E(L, "zext i8 %s to i32", ll_mask_bits(L, bits_vec));
    b = E(L, "or i32 %s, 256", b);
    ll_declare(L, "@llvm.cttz.i32", "declare i32 @llvm.cttz.i32(i32, i1 immarg)");
    return E(L, "call i32 @llvm.cttz.i32(i32 %s, i1 true)", b);
}

// ---------------------------------------------------------------------------
// Functions

static bool ll_queue(LL *L, u32 fi) {
    if (!L->queued[fi]) {
        L->queued[fi] = 1;
        L->queue[L->queue_count++] = fi;
        IrFunc *f = L->m->fns[fi];
        char name[512];
        cv_name(L->G, f, name, sizeof name);
        for (char *p = name; *p; p++) if (*p == '"' || *p == '\\') *p = '\'';   // a type argument: extern "C" fn(...)
        bool clash = false;
        for (u32 q = 0; q + 1 < L->queue_count; q++) if (!strcmp(L->fname[L->queue[q]], ls(L, "@\"%s\"", name))) clash = true;
        L->fname[fi] = clash ? ls(L, "@\"%s#%u\"", name, fi) : ls(L, "@\"%s\"", name);
    }
    return true;
}

// Whether a function can fail (bounds, expect, unreachable, a dispatch, a call that can).
static bool ll_can_fail(LL *L, u32 fi) {
    if (L->may_fail[fi]) return L->may_fail[fi] == 2;
    L->may_fail[fi] = 1;   // a recursion assumes not; the rest of the cycle decides
    IrFunc *f = L->m->fns[fi];
    bool can = false;
    for (IrValue v = 1; v < f->inst_count && !can; v++) {
        IrInst *in = &f->insts[v];
        if (in->removed) continue;
        switch (in->op) {
        case IR_BOUNDS: case IR_EXPECT: case IR_UNREACHABLE: case IR_DISPATCH: case IR_CALL_PTR: can = true; break;
        case IR_CALL: can = ll_can_fail(L, in->imm); break;
        default: break;
        }
    }
    if (can) L->may_fail[fi] = 2;
    return can;
}

static const char *ll_sig_params(LL *L, IrFunc *g) {
    LBuf b = { 0 };
    if (ll_ret_mem(L, g)) lb_put(&b, "ptr noalias %sret, ");
    for (u32 i = 0; i < g->param_count; i++) {
        if (ll_param_mem(L, g, i)) { lb_printf(&b, "ptr noalias readonly %%a%u, ", i); continue; }
        lb_printf(&b, "%s %%a%u, ", ll_vty(L, g->param_types[i], g->kind != FK_FN && g->param_varying[i]), i);
    }
    lb_put(&b, "ptr %ctx");
    if (g->kind != FK_FN) lb_printf(&b, ", <%u x i32> %%mask", NL);
    const char *r = ls(L, "%s", b.p ? b.p : "");
    free(b.p);
    return r;
}

static const char *ll_ret_ty(LL *L, IrFunc *g) {
    if (!g->ret || g->ret == L->t->t_void || ll_ret_mem(L, g)) return "void";
    return ll_vty(L, g->ret, g->kind != FK_FN && g->ret_varying);
}

// Calls Lane function fi with IR arguments `args` under `mask` (0: all lanes).
static const char *ll_call(LL *L, u32 fi, const u32 *args, u32 n, IrValue mask) {
    IrFunc *g = L->m->fns[fi];
    ll_queue(L, fi);
    LBuf b = { 0 };
    const char *sret = NULL;
    if (ll_ret_mem(L, g)) {
        sret = ll_mem_new(L, g->ret);
        lb_printf(&b, "ptr %s, ", sret);
    }
    for (u32 i = 0; i < n && i < g->param_count; i++) {
        if (ll_param_mem(L, g, i)) { lb_printf(&b, "ptr %s, ", lval_mem(L, args[i])); continue; }
        bool pv = g->kind != FK_FN && g->param_varying[i];
        const char *a = ll_wide_ty(L, g->param_types[i], pv) ? lval_w(L, args[i]) : lval(L, args[i], pv);
        lb_printf(&b, "%s %s, ", ll_vty(L, g->param_types[i], pv), a);
    }
    lb_put(&b, "ptr %ctx");
    if (g->kind != FK_FN) lb_printf(&b, ", <%u x i32> %s", NL, ll_mask_w(L, mask));
    const char *rt = ll_ret_ty(L, g);
    const char *r = NULL;
    if (!strcmp(rt, "void")) EV(L, "call fastcc void %s(%s)", L->fname[fi], b.p);
    else r = E(L, "call fastcc %s %s(%s)", rt, L->fname[fi], b.p);
    free(b.p);
    if (ll_can_fail(L, fi)) ll_check_failed(L);
    return sret ? sret : r;
}

// Windows x64 C calls: a value of 1, 2, 4 or 8 bytes in a register (floats in xmm), else a
// pointer to a copy; a result of another size through a pointer the caller passes first.
static const char *ll_c_arg_ty(LL *L, TypeId t) {
    LSc s = lsc(L, t);
    if (s.k == LK_FLOAT) return sc_ty(L, s);
    if (s.k == LK_PTR) return "ptr";
    u64 size = type_size(L->c, t);
    if (size == 1 || size == 2 || size == 4 || size == 8) return ls(L, "i%llu", (unsigned long long)size * 8);
    return "ptr";
}

static const char *ll_entry_alloca(LL *L, u64 size, u32 align) {
    const char *name = ls(L, "%%m%u", L->tmp++);
    lb_printf(&L->entry, "  %s = alloca [%llu x i8], align %u\n", name, (unsigned long long)(size ? size : 1), align);
    return name;
}

// A value as C receives it (ll_c_arg_ty).
static const char *ll_to_c(LL *L, const char *x, TypeId t) {
    LSc s = lsc(L, t);
    if (s.k == LK_FLOAT || s.k == LK_PTR) return x;
    u64 size = type_size(L->c, t);
    const char *ct = ll_c_arg_ty(L, t);
    if (s.k == LK_INT && 8 * size == s.bits) return x;
    // Through memory: the value's memory layout, read as the register or passed by address.
    const char *tmp = ll_entry_alloca(L, size + 8, 16);
    EV(L, "store i64 0, ptr %s, align 8", tmp);
    mem_store(L, tmp, x, t);
    if (!strcmp(ct, "ptr")) return tmp;
    return E(L, "load %s, ptr %s, align 8", ct, tmp);
}

static const char *ll_call_c(LL *L, const char *target, IrInst *in) {
    u32 *items = ir_list_items(L->f, in->list);
    u32 n = ir_list_count(L->f, in->list);
    TypeId rt = in->type;
    bool has_ret = rt && rt != L->t->t_void;
    u64 rsize = has_ret ? type_size(L->c, rt) : 0;
    LSc rs = has_ret ? lsc(L, rt) : (LSc){ LK_OTHER, 0, 0 };
    bool fret = rs.k == LK_FLOAT;
    bool big_ret = has_ret && !fret && rs.k != LK_PTR && rsize != 1 && rsize != 2 && rsize != 4 && rsize != 8;
    LBuf b = { 0 };
    const char *ret_mem = NULL;
    if (big_ret) {
        ret_mem = ll_entry_alloca(L, rsize, 16);
        lb_printf(&b, "ptr %s", ret_mem);
    }
    for (u32 i = 0; i < n; i++) {
        if (lvy(L, items[i])) { ll_fail(L, in->node, "a varying argument to a C function"); free(b.p); return NULL; }
        TypeId t = lvtype(L, items[i]);
        lb_printf(&b, "%s%s %s", b.n ? ", " : "", ll_c_arg_ty(L, t), ll_to_c(L, lval(L, items[i], false), t));
    }
    const char *crt = !has_ret || big_ret ? "void" : ll_c_arg_ty(L, rt);
    const char *r = NULL;
    if (!strcmp(crt, "void")) EV(L, "call void %s(%s)", target, b.p ? b.p : "");
    else r = E(L, "call %s %s(%s)", crt, target, b.p ? b.p : "");
    free(b.p);
    if (!has_ret) return NULL;
    if (big_ret) return mem_load(L, ret_mem, rt);
    if (fret || rs.k == LK_PTR || (rs.k == LK_INT && 8 * rsize == rs.bits)) return r;
    const char *tmp = ll_entry_alloca(L, 8, 8);
    EV(L, "store %s %s, ptr %s, align 8", crt, r, tmp);
    return mem_load(L, tmp, rt);
}

static const char *ll_extern_decl(LL *L, Symbol *s, IrInst *in) {
    const char *name = ls(L, "@%.*s", (int)s->name.len, s->name.ptr);
    u32 *items = ir_list_items(L->f, in->list);
    u32 n = ir_list_count(L->f, in->list);
    TypeId rt = in->type;
    bool has_ret = rt && rt != L->t->t_void;
    u64 rsize = has_ret ? type_size(L->c, rt) : 0;
    LSc rs = has_ret ? lsc(L, rt) : (LSc){ LK_OTHER, 0, 0 };
    bool big_ret = has_ret && rs.k != LK_FLOAT && rs.k != LK_PTR && rsize != 1 && rsize != 2 && rsize != 4 && rsize != 8;
    LBuf b = { 0 };
    if (big_ret) lb_put(&b, "ptr");
    for (u32 i = 0; i < n; i++) lb_printf(&b, "%s%s", b.n ? ", " : "", ll_c_arg_ty(L, lvtype(L, items[i])));
    const char *crt = !has_ret || big_ret ? "void" : ll_c_arg_ty(L, rt);
    ll_declare(L, name, ls(L, "declare %s %s(%s)", crt, name, b.p ? b.p : ""));
    free(b.p);
    return name;
}

static void ll_record_extern(LL *L, u32 sym) {
    NGen *G = L->G;
    for (u32 k = 0; k < G->extern_count; k++) if (G->externs[k] == sym) return;
    if (G->extern_count < ARRAY_COUNT(G->externs)) G->externs[G->extern_count++] = sym;
}

static const char *ll_helper1(LL *L, const char *name, LSc s, const char *x, bool v) {
    const char *t = sc_ty(L, s);
    const char *fn = ls(L, "@%s", name);
    ll_declare(L, fn, ls(L, "declare %s %s(%s)", t, fn, t));
    if (!v) return E(L, "call %s %s(%s %s)", t, fn, t, x);
    const char *r = "zeroinitializer";
    for (u32 k = 0; k < NL; k++) {
        const char *e = E(L, "extractelement %s %s, i64 %u", lvt(L, t), x, k);
        const char *y = E(L, "call %s %s(%s %s)", t, fn, t, e);
        r = E(L, "insertelement %s %s, %s %s, i64 %u", lvt(L, t), r, t, y, k);
    }
    return r;
}

static const char *ll_helper2(LL *L, const char *name, LSc s, const char *x, const char *y, bool v) {
    const char *t = sc_ty(L, s);
    const char *fn = ls(L, "@%s", name);
    ll_declare(L, fn, ls(L, "declare %s %s(%s, %s)", t, fn, t, t));
    if (!v) return E(L, "call %s %s(%s %s, %s %s)", t, fn, t, x, t, y);
    const char *r = "zeroinitializer";
    for (u32 k = 0; k < NL; k++) {
        const char *a = E(L, "extractelement %s %s, i64 %u", lvt(L, t), x, k);
        const char *b = E(L, "extractelement %s %s, i64 %u", lvt(L, t), y, k);
        const char *z = E(L, "call %s %s(%s %s, %s %s)", t, fn, t, a, t, b);
        r = E(L, "insertelement %s %s, %s %s, i64 %u", lvt(L, t), r, t, z, k);
    }
    return r;
}

// min and max as the interpreter: a NaN x gives y; otherwise y if it is smaller (larger), else x.
static const char *fminmax(LL *L, bool is_min, LSc s, bool v, const char *x, const char *y) {
    const char *t = sc_tyv(L, s, v), *bt = v ? lvt(L, "i1") : "i1";
    const char *nan = E(L, "fcmp uno %s %s, %s", t, x, x);
    const char *c = E(L, "fcmp %s %s %s, %s", is_min ? "olt" : "ogt", t, y, x);
    const char *m = E(L, "select %s %s, %s %s, %s %s", bt, c, t, y, t, x);
    return E(L, "select %s %s, %s %s, %s %s", bt, nan, t, y, t, m);
}

static const char *ll_math(LL *L, IrInst *in, bool v) {
    IrFunc *f = L->f;
    TypeId at = lvtype(L, in->a);
    LSc s = lsc(L, eelem(L, at)), sr = lsc(L, eelem(L, in->type));
    u32 E_ = ecount(L, at);
    const char *A = lval(L, in->a, v), *B = in->b ? lval(L, in->b, v) : NULL, *C = in->c ? lval(L, in->c, v) : NULL;
    const char *t = sc_tyv(L, s, v);
    u32 kind = in->imm;
    if (kind == MATH_DOT || kind == MATH_LENGTH || kind == MATH_NORMALIZE) {
        // The first product, then a fused multiply-add per element, in order.
        const char *acc = NULL;
        const char *fma = ls(L, "@llvm.fma.%s", intr_suffix(L, s, v));
        ll_declare(L, fma, ls(L, "declare %s %s(%s, %s, %s)", t, fma, t, t, t));
        for (u32 e = 0; e < E_; e++) {
            const char *x = eget(L, A, at, v, e), *y = kind == MATH_DOT ? eget(L, B, at, v, e) : x;
            acc = !e ? E(L, "fmul %s %s, %s", t, x, y) : E(L, "call %s %s(%s %s, %s %s, %s %s)", t, fma, t, x, t, y, t, acc);
        }
        if (kind == MATH_DOT) return acc;
        const char *len = intr(L, "sqrt", s, v, ls(L, "%s %s", t, acc));
        if (kind == MATH_LENGTH) return len;
        const char *r = "zeroinitializer";
        for (u32 e = 0; e < E_; e++) r = eset(L, r, at, v, e, E(L, "fdiv %s %s, %s", t, eget(L, A, at, v, e), len));
        return r;
    }
    if (kind == MATH_CROSS) {
        const char *a[3], *b[3], *r = "zeroinitializer";
        for (u32 e = 0; e < 3; e++) { a[e] = eget(L, A, at, v, e); b[e] = eget(L, B, at, v, e); }
        for (u32 e = 0; e < 3; e++) {
            u32 j = (e + 1) % 3, k = (e + 2) % 3;
            const char *p = E(L, "fmul %s %s, %s", t, a[j], b[k]), *q = E(L, "fmul %s %s, %s", t, a[k], b[j]);
            r = eset(L, r, at, v, e, E(L, "fsub %s %s, %s", t, p, q));
        }
        return r;
    }
    (void)f;
    const char *r = "zeroinitializer";
    TypeId bt_type = in->b ? lvtype(L, in->b) : 0;
    LSc sb = in->b ? lsc(L, eelem(L, bt_type)) : s;
    for (u32 e = 0; e < E_; e++) {
        const char *x = eget(L, A, at, v, e);
        const char *y = B ? (ecount(L, bt_type) > 1 ? eget(L, B, bt_type, v, e) : B) : NULL;
        const char *z = C ? (ecount(L, lvtype(L, in->c)) > 1 ? eget(L, C, lvtype(L, in->c), v, e) : C) : NULL;
        const char *res = NULL;
        if (kind >= MATH_POPCOUNT) {
            const char *st = sc_tyv(L, s, v);
            switch (kind) {
            case MATH_POPCOUNT: res = intr(L, "ctpop", s, v, ls(L, "%s %s", st, x)); break;
            case MATH_CLZ: res = intr(L, "ctlz", s, v, ls(L, "%s %s, i1 false", st, x)); break;
            case MATH_CTZ: res = intr(L, "cttz", s, v, ls(L, "%s %s, i1 false", st, x)); break;
            case MATH_BIT_REVERSE: res = intr(L, "bitreverse", s, v, ls(L, "%s %s", st, x)); break;
            case MATH_BYTE_SWAP: {
                u32 bytes = (s.bits + 7) / 8;
                if (bytes == 1) { res = x; break; }
                LSc s64 = { LK_INT, 0, 64 };
                const char *w = to_i64(L, x, (LSc){ LK_INT, 0, s.bits }, v);
                w = intr(L, "bswap", s64, v, ls(L, "%s %s", sc_tyv(L, s64, v), w));
                w = E(L, "lshr %s %s, %s", sc_tyv(L, s64, v), w, int_lit(L, s64, v, 64 - 8 * bytes));
                res = from_i64(L, w, s, v);
            } break;
            case MATH_ROTL: case MATH_ROTR: {
                LSc s32 = { LK_INT, 0, 32 };
                const char *amt = int_resize(L, y, (LSc){ LK_INT, 0, sb.bits }, s32, v);
                amt = E(L, "urem %s %s, %s", sc_tyv(L, s32, v), amt, int_lit(L, s32, v, s.bits));
                amt = int_resize(L, amt, s32, (LSc){ LK_INT, 0, s.bits }, v);
                res = intr(L, kind == MATH_ROTL ? "fshl" : "fshr", s, v, ls(L, "%s %s, %s %s, %s %s", st, x, st, x, st, amt));
            } break;
            }
            res = int_resize(L, res, (LSc){ LK_INT, 0, s.bits }, sr, v);
        } else if (s.k == LK_FLOAT) {
            bool f32 = s.bits == 32;
            switch (kind) {
            case MATH_ABS: res = intr(L, "fabs", s, v, ls(L, "%s %s", t, x)); break;
            case MATH_SQRT: res = intr(L, "sqrt", s, v, ls(L, "%s %s", t, x)); break;
            case MATH_FLOOR: res = intr(L, "floor", s, v, ls(L, "%s %s", t, x)); break;
            case MATH_CEIL: res = intr(L, "ceil", s, v, ls(L, "%s %s", t, x)); break;
            case MATH_ROUND: res = intr(L, "roundeven", s, v, ls(L, "%s %s", t, x)); break;
            case MATH_FMA: res = intr(L, "fma", s, v, ls(L, "%s %s, %s %s, %s %s", t, x, t, y, t, z)); break;
            case MATH_MIN: res = fminmax(L, true, s, v, x, y); break;
            case MATH_MAX: res = fminmax(L, false, s, v, x, y); break;
            case MATH_CLAMP: res = fminmax(L, true, s, v, fminmax(L, false, s, v, x, y), z); break;
            case MATH_SIN: res = ll_helper1(L, f32 ? "nh_sinf" : "nh_sin", s, x, v); break;
            case MATH_COS: res = ll_helper1(L, f32 ? "nh_cosf" : "nh_cos", s, x, v); break;
            case MATH_TAN: res = ll_helper1(L, f32 ? "nh_tanf" : "nh_tan", s, x, v); break;
            case MATH_EXP: res = ll_helper1(L, f32 ? "nh_expf" : "nh_exp", s, x, v); break;
            case MATH_LOG: res = ll_helper1(L, f32 ? "nh_logf" : "nh_log", s, x, v); break;
            case MATH_POW: res = ll_helper2(L, f32 ? "nh_powf" : "nh_pow", s, x, y, v); break;
            default: ll_fail(L, in->node, "math function %s", ir_math_names[kind]); return A;
            }
        } else {
            const char *st = sc_tyv(L, s, v), *bt = v ? lvt(L, "i1") : "i1";
            switch (kind) {
            case MATH_ABS: res = s.sg ? intr(L, "abs", s, v, ls(L, "%s %s, i1 false", st, x)) : x; break;
            case MATH_MIN: res = intr(L, s.sg ? "smin" : "umin", s, v, ls(L, "%s %s, %s %s", st, x, st, y)); break;
            case MATH_MAX: res = intr(L, s.sg ? "smax" : "umax", s, v, ls(L, "%s %s, %s %s", st, x, st, y)); break;
            case MATH_CLAMP: {
                const char *lo = E(L, "icmp %s %s %s, %s", s.sg ? "slt" : "ult", st, x, y);
                const char *hi = E(L, "icmp %s %s %s, %s", s.sg ? "sgt" : "ugt", st, x, z);
                res = E(L, "select %s %s, %s %s, %s %s", bt, hi, st, z, st, x);
                res = E(L, "select %s %s, %s %s, %s %s", bt, lo, st, y, st, res);
            } break;
            default: ll_fail(L, in->node, "math function %s on integers", ir_math_names[kind]); return A;
            }
        }
        r = E_ > 1 ? eset(L, r, in->type, v, e, res) : res;
    }
    return r;
}

// Cross-lane reductions in the interpreter's tree order: pairs, then pairs of pairs.
static const char *ll_combine(LL *L, u32 kind, LSc s, const char *a, const char *b) {
    const char *t = lvt(L, sc_ty(L, s));
    if (s.k == LK_FLOAT) {
        if (kind == RED_ADD) return E(L, "fadd %s %s, %s", t, a, b);
        return fminmax(L, kind == RED_MIN, s, true, a, b);
    }
    if (s.k == LK_BOOL) return E(L, "%s %s %s, %s", kind == RED_AND ? "and" : "or", t, a, b);
    switch (kind) {
    case RED_ADD: return E(L, "add %s %s, %s", t, a, b);
    case RED_AND: return E(L, "and %s %s, %s", t, a, b);
    case RED_OR: return E(L, "or %s %s, %s", t, a, b);
    case RED_MIN: return intr(L, s.sg ? "smin" : "umin", s, true, ls(L, "%s %s, %s %s", t, a, t, b));
    default: return intr(L, s.sg ? "smax" : "umax", s, true, ls(L, "%s %s, %s %s", t, a, t, b));
    }
}

static const char *ll_identity(LL *L, u32 kind, LSc s) {
    if (s.k == LK_FLOAT) {
        double d = kind == RED_ADD ? 0.0 : kind == RED_MIN ? INFINITY : -INFINITY;
        u64 b;
        memcpy(&b, &d, 8);
        return ls(L, "0x%016llX", (unsigned long long)b);
    }
    if (s.k == LK_BOOL) return kind == RED_AND ? "true" : "false";
    i64 v = kind == RED_ADD || kind == RED_OR ? 0 : kind == RED_AND ? -1 : kind == RED_MIN ? imax_of(s) : imin_of(s);
    return ls(L, "%lld", (long long)v);
}

static const char *ll_reduce_vec(LL *L, u32 kind, LSc s, const char *x, const char *mask) {
    const char *t = lvt(L, sc_ty(L, s));
    const char *id = ls(L, "splat (%s %s)", sc_ty(L, s), ll_identity(L, kind, s));
    const char *cur = E(L, "select <%u x i1> %s, %s %s, %s %s", NL, mask, t, x, t, id);
    for (u32 stride = 1; stride < NL; stride *= 2) {
        LBuf b = { 0 };
        lb_put(&b, "<");
        for (u32 k = 0; k < NL; k++) {
            if (k) lb_put(&b, ", ");
            if (k % (2 * stride) == 0 && k + stride < NL) lb_printf(&b, "i32 %u", k + stride);
            else lb_put(&b, "i32 poison");
        }
        lb_put(&b, ">");
        const char *sh = E(L, "shufflevector %s %s, %s poison, <%u x i32> %s", t, cur, t, NL, b.p);
        free(b.p);
        cur = ll_combine(L, kind, s, cur, sh);
    }
    return E(L, "extractelement %s %s, i64 0", t, cur);
}

// The value in lane `lane` (an i32 operand) of a varying value of the type.
static const char *ll_lane_of(LL *L, const char *x, TypeId type, const char *lane) {
    if (ll_scalar(L, type)) return E(L, "extractelement %s %s, i32 %s", ll_ty(L, type, true), x, lane);
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a lane of a value of this type"); return "zeroinitializer"; }
    const char *r = "zeroinitializer";
    for (u32 i = 0; i < lv->n; i++) {
        const char *path = ll_path(L, &lv->l[i]);
        const char *e = E(L, "extractvalue %s %s%s", ll_ty(L, type, true), x, path);
        e = E(L, "extractelement %s %s, i32 %s", ll_ty(L, lv->l[i].t, true), e, lane);
        r = E(L, "insertvalue %s %s, %s %s%s", ll_ty(L, type, false), r, ll_ty(L, lv->l[i].t, false), e, path);
    }
    return r;
}

// A varying value with lanes taken from lanes idx (<8 x i32>, each 0..7).
static const char *ll_permute(LL *L, const char *x, TypeId type, const char *idx) {
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a shuffle of a value of this type"); return x; }
    bool scalar = ll_scalar(L, type);
    const char *r = "zeroinitializer";
    for (u32 i = 0; i < lv->n; i++) {
        LSc s = lsc(L, lv->l[i].t);
        const char *lt = lvt(L, sc_ty(L, s));
        const char *path = scalar ? "" : ll_path(L, &lv->l[i]);
        const char *e = scalar ? x : E(L, "extractvalue %s %s%s", ll_ty(L, type, true), x, path);
        const char *p;
        if (mem_bytes(s) == 4 && s.k != LK_BOOL) {
            ll_declare(L, "@llvm.x86.avx2.permd", "declare <8 x i32> @llvm.x86.avx2.permd(<8 x i32>, <8 x i32>)");
            const char *w = s.k == LK_FLOAT || s.bits != 32 ? E(L, "bitcast %s %s to <8 x i32>", lt, s.k == LK_FLOAT ? e : E(L, "zext %s %s to <8 x i32>", lt, e)) : e;
            if (s.k == LK_INT && s.bits != 32) w = E(L, "zext %s %s to <8 x i32>", lt, e);
            else if (s.k == LK_FLOAT) w = E(L, "bitcast %s %s to <8 x i32>", lt, e);
            else w = e;
            p = E(L, "call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %s, <8 x i32> %s)", w, idx);
            if (s.k == LK_FLOAT) p = E(L, "bitcast <8 x i32> %s to %s", p, lt);
            else if (s.bits != 32) p = E(L, "trunc <8 x i32> %s to %s", p, lt);
        } else {
            p = "poison";
            for (u32 k = 0; k < NL; k++) {
                const char *j = E(L, "extractelement <%u x i32> %s, i64 %u", NL, idx, k);
                const char *y = E(L, "extractelement %s %s, i32 %s", lt, e, j);
                p = E(L, "insertelement %s %s, %s %s, i64 %u", lt, p, sc_ty(L, s), y, k);
            }
        }
        if (scalar) return p;
        r = E(L, "insertvalue %s %s, %s %s%s", ll_ty(L, type, true), r, lt, p, path);
    }
    return r;
}

// An aggregate's member index for EXTRACT/INSERT/MAKE: LLVM's index of member i.
static u32 member_count_ll(LL *L, TypeId agg) {
    const Type *ty = type_get(L->t, agg);
    switch ((TypeKind)ty->kind) {
    case TY_STRUCT: case TY_RESOURCES: return L->c->syms[ty->decl]->field_count;
    case TY_TUPLE: return type_tuple_count(L->t, agg);
    case TY_ARRAY: case TY_VECTOR: case TY_MATRIX: return (u32)ty->count;
    default: return 0;
    }
}

static TypeId member_type_ll(LL *L, TypeId agg, u32 i) {
    const Type *ty = type_get(L->t, agg);
    switch ((TypeKind)ty->kind) {
    case TY_STRUCT: case TY_RESOURCES: type_size(L->c, agg); return L->c->syms[ty->decl]->fields[i].type;
    case TY_TUPLE: return type_tuple_elem(L->t, agg, i);
    case TY_ARRAY: case TY_VECTOR: return ty->elem;
    case TY_MATRIX: return type_vector(L->t, ty->elem, ty->bits);
    default: return agg;
    }
}

// A varying value with lane `lane` (a constant) replaced by the uniform y.
static const char *ll_set_lane(LL *L, const char *x, TypeId type, u32 lane, const char *y) {
    if (ll_scalar(L, type)) return E(L, "insertelement %s %s, %s %s, i32 %u", ll_ty(L, type, true), x, ll_ty(L, type, false), y, lane);
    LLeaves *lv = ll_leaves(L, type);
    if (lv->state != 1) { ll_fail(L, 0, "a lane of a value of this type"); return x; }
    for (u32 i = 0; i < lv->n; i++) {
        const char *path = ll_path(L, &lv->l[i]);
        const char *lt = ll_ty(L, lv->l[i].t, true);
        const char *e = E(L, "extractvalue %s %s%s", ll_ty(L, type, false), y, path);
        const char *w = E(L, "extractvalue %s %s%s", ll_ty(L, type, true), x, path);
        w = E(L, "insertelement %s %s, %s %s, i32 %u", lt, w, ll_ty(L, lv->l[i].t, false), e, lane);
        x = E(L, "insertvalue %s %s, %s %s%s", ll_ty(L, type, true), x, lt, w, path);
    }
    return x;
}

// EXTRACT_DYN / INSERT_DYN on an aggregate of more than 64 members (an array):
// through a stack copy, one lane at a time for a varying index. Out of range
// reads zeros and writes nothing.
static const char *ll_dyn_big(LL *L, IrInst *in, const char *A, const char *aty, TypeId mt, const char *idx, bool iv, bool V) {
    u32 n = member_count_ll(L, lvtype(L, in->a));
    const char *slot = ls(L, "%%m%u", L->tmp++);
    lb_printf(&L->entry, "  %s = alloca %s, align 32\n", slot, aty);
    EV(L, "store %s %s, ptr %s, align 32", aty, A, slot);
    const char *et = ll_ty(L, mt, V);
    bool extract = in->op == IR_EXTRACT_DYN;
    const char *X = extract ? NULL : lval(L, in->c, V);
    if (!iv) {
        const char *ok = E(L, "icmp ult i64 %s, %u", idx, n);
        const char *at = E(L, "getelementptr %s, ptr %s, i64 0, i64 %s", aty, slot, E(L, "select i1 %s, i64 %s, i64 0", ok, idx));
        const char *e = E(L, "load %s, ptr %s, align 1", et, at);
        if (extract) return E(L, "select i1 %s, %s %s, %s zeroinitializer", ok, et, e, et);
        EV(L, "store %s %s, ptr %s, align 1", et, E(L, "select i1 %s, %s %s, %s %s", ok, et, X, et, e), at);
        return E(L, "load %s, ptr %s, align 32", aty, slot);
    }
    const char *R = extract ? "zeroinitializer" : NULL;
    for (u32 k = 0; k < NL; k++) {
        const char *ik = E(L, "extractelement <%u x i64> %s, i32 %u", NL, idx, k);
        const char *ok = E(L, "icmp ult i64 %s, %u", ik, n);
        const char *at = E(L, "getelementptr %s, ptr %s, i64 0, i64 %s", aty, slot, E(L, "select i1 %s, i64 %s, i64 0", ok, ik));
        const char *e = E(L, "load %s, ptr %s, align 1", et, at);
        const char *ut = ll_ty(L, mt, false);
        if (extract) {
            // Lane k of member idx[k] (V: the aggregate is varying), or zero.
            const char *u = V ? ll_lane_of(L, e, mt, ls(L, "%u", k)) : e;
            u = E(L, "select i1 %s, %s %s, %s zeroinitializer", ok, ut, u, ut);
            R = ll_set_lane(L, R, mt, k, u);
        } else {
            const char *u = ll_lane_of(L, X, mt, ls(L, "%u", k));
            const char *w = ll_set_lane(L, e, mt, k, u);
            EV(L, "store %s %s, ptr %s, align 1", et, E(L, "select i1 %s, %s %s, %s %s", ok, et, w, et, e), at);
        }
    }
    return extract ? R : E(L, "load %s, ptr %s, align 32", aty, slot);
}

static const char *ll_kernel_id(LL *L, IrInst *in, bool v) {
    i32 off = in->op == IR_GLOBAL_ID ? CTX_OFF(global_id) : in->op == IR_LOCAL_ID ? CTX_OFF(local_id)
            : in->op == IR_GROUP_ID ? CTX_OFF(group_id) : CTX_OFF(group_count);
    bool per_lane = in->op == IR_GLOBAL_ID || in->op == IR_LOCAL_ID;
    u32 dims = ecount(L, in->type);
    const char *ty = ll_ty(L, in->type, v);
    const char *r = "zeroinitializer";
    for (u32 d = 0; d < dims && d < 3; d++) {
        const char *p = ll_ctx_field(L, off + (i32)(per_lane ? 4 * NL * d : 4 * d));
        const char *x;
        if (per_lane && v) x = E(L, "load <%u x i32>, ptr %s, align 4", NL, p);
        else {
            x = E(L, "load i32, ptr %s, align 4", p);
            if (v) x = ll_bcast(L, x, L->t->t_u32);
        }
        r = dims > 1 ? E(L, "insertvalue %s %s, %s %s, %u", ty, r, v ? lvt(L, "i32") : "i32", x, d) : x;
    }
    return r;
}

static const char *ll_bitcast(LL *L, IrInst *in, bool v) {
    TypeId at = lvtype(L, in->a);
    LSc fs = lsc(L, at), ts = lsc(L, in->type);
    const char *x = lval(L, in->a, v);
    bool int_like = (fs.k == LK_INT || fs.k == LK_BOOL || fs.k == LK_PTR) && (ts.k == LK_INT || ts.k == LK_BOOL || ts.k == LK_PTR);
    if (int_like) {
        // The source's bits, zero-extended, as the target (normalized to its width).
        const char *w = to_i64(L, x, (LSc){ fs.k == LK_PTR ? LK_PTR : fs.k, 0, fs.bits }, v);
        if (ts.k == LK_BOOL) return E(L, "icmp ne %s %s, zeroinitializer", v ? lvt(L, "i64") : "i64", w);
        return from_i64(L, w, ts, v);
    }
    if (fs.k != LK_OTHER && ts.k != LK_OTHER && mem_bytes(fs) == mem_bytes(ts) && fs.k != LK_BOOL && ts.k != LK_BOOL) {
        const char *ft = sc_tyv(L, fs, v), *tt = sc_tyv(L, ts, v);
        if (fs.k == LK_INT && fs.bits != 8 * mem_bytes(fs)) x = int_resize(L, x, fs, (LSc){ LK_INT, 0, (u16)(8 * mem_bytes(fs)) }, v), ft = sc_tyv(L, (LSc){ LK_INT, 0, (u16)(8 * mem_bytes(fs)) }, v);
        if (ts.k == LK_INT && ts.bits != 8 * mem_bytes(ts)) {
            LSc w = { LK_INT, 0, (u16)(8 * mem_bytes(ts)) };
            const char *y = E(L, "bitcast %s %s to %s", ft, x, sc_tyv(L, w, v));
            return int_resize(L, y, w, ts, v);
        }
        return E(L, "bitcast %s %s to %s", ft, x, tt);
    }
    // Vectors of equal element size and count: element by element.
    const Type *fa = type_get(L->t, at), *ta = type_get(L->t, in->type);
    if (fa->kind == TY_VECTOR && ta->kind == TY_VECTOR && fa->count == ta->count) {
        LSc fe = lsc(L, fa->elem), te = lsc(L, ta->elem);
        if (fe.k != LK_OTHER && te.k != LK_OTHER && fe.k != LK_BOOL && te.k != LK_BOOL && mem_bytes(fe) == mem_bytes(te) &&
            (fe.k != LK_INT || fe.bits == 8 * mem_bytes(fe)) && (te.k != LK_INT || te.bits == 8 * mem_bytes(te))) {
            const char *r = "zeroinitializer";
            for (u32 e = 0; e < fa->count; e++) {
                const char *y = E(L, "bitcast %s %s to %s", sc_tyv(L, fe, v), eget(L, x, at, v, e), sc_tyv(L, te, v));
                r = eset(L, r, in->type, v, e, y);
            }
            return r;
        }
    }
    if (v) { ll_fail(L, in->node, "a varying bitcast between these types"); return "zeroinitializer"; }
    // Through memory: the source's bytes, zero-filled to the target's size.
    u64 fsz = type_size(L->c, at), tsz = type_size(L->c, in->type);
    const char *tmp = ll_entry_alloca(L, (fsz > tsz ? fsz : tsz) + 8, 16);
    EV(L, "call void @llvm.memset.p0.i64(ptr %s, i8 0, i64 %llu, i1 false)", tmp, (unsigned long long)tsz);
    mem_store(L, tmp, x, at);
    return mem_load(L, tmp, in->type);
}

// One IR instruction. Returns false if the block ended (a terminator).
// The program's constant data: a symbol of the executable, or (JIT) the module's own memory.
static const char *ll_data_base(LL *L) { return L->jit ? E(L, "load ptr, ptr @__lane_data_p, align 8") : "@__lane_data"; }

// Whether a varying access's lanes are consecutive values of its type: a linear index
// (ACC_CONTIGUOUS) straight into elements of that size. (Not a field of each element: then
// the lanes are an element apart, and the access is a gather.)
static bool ll_dense(LL *L, IrInst *in, TypeId type) {
    if (in->flags != ACC_CONTIGUOUS || !ll_scalar(L, type)) return false;
    IrInst *a = &L->f->insts[in->a];
    if (a->op != IR_ELEM_ADDR) return false;
    return type_size(L->c, type_get(L->t, a->type)->elem) == type_size(L->c, type);
}

// Varying x / d and x % d for a uniform d (integers of 32 bits or fewer): AVX2 has no vector
// division (LLVM would divide lane by lane), so as the x86 backend does, by a multiplier made
// from d at run time (Granlund and Montgomery: for d >= 1, l = ceil(log2 d), m = 2^32 (2^l - d)
// / d + 1, x / d = (t + ((x - t) >> min(l, 1))) >> max(l - 1, 0) with t = (m x) >> 32).
// Signed: the same on |x| and |d|, negated when the signs differ. Lane's rules hold: x / 0 is 0,
// x % 0 is x, MIN / -1 is MIN and x % -1 is 0.
static const char *ll_div_uniform_vec(LL *L, u8 op, LSc s, const char *x, const char *d);
static const char *ll_lane0(LL *L, IrValue v, u32 depth);

// The same with a linear dividend (lane k is x0 + k, ll_lane0): when the gang does not cross a
// multiple of d (x0 % d + 7 < d), the quotient is x0 / d in every lane and the remainder
// x0 % d + k, from one scalar division (by the same multiplier). blur's i / w and i % w.
static const char *ll_div_uniform(LL *L, u8 op, LSc s, IrValue xv, const char *d) {
    const char *x = lval(L, xv, true);
    const char *x0 = !s.sg && s.bits == 32 ? ll_lane0(L, xv, 0) : NULL;
    if (!x0) return ll_div_uniform_vec(L, op, s, x, d);
    const char *dd = E(L, "select i1 %s, i32 1, i32 %s", E(L, "icmp eq i32 %s, 0", d), d);
    // x0 / dd by the multiplier (made once: LLVM hoists it; it divides by a variable d with div).
    ll_declare(L, "@llvm.ctlz.i32", "declare i32 @llvm.ctlz.i32(i32, i1 immarg)");
    const char *l = E(L, "sub i32 32, %s", E(L, "call i32 @llvm.ctlz.i32(i32 %s, i1 false)", E(L, "sub i32 %s, 1", dd)));
    const char *l64 = E(L, "zext i32 %s to i64", l), *d64 = E(L, "zext i32 %s to i64", dd);
    const char *m = E(L, "add i64 %s, 1", E(L, "udiv i64 %s, %s", E(L, "shl i64 %s, 32", E(L, "sub i64 %s, %s", E(L, "shl i64 1, %s", l64), d64)), d64));
    m = E(L, "and i64 %s, 4294967295", m);
    const char *sh1 = E(L, "select i1 %s, i32 0, i32 1", E(L, "icmp eq i32 %s, 0", l));
    const char *sh2 = E(L, "select i1 %s, i32 0, i32 %s", E(L, "icmp eq i32 %s, 0", l), E(L, "sub i32 %s, 1", l));
    const char *t = E(L, "trunc i64 %s to i32", E(L, "lshr i64 %s, 32", E(L, "mul i64 %s, %s", E(L, "zext i32 %s to i64", x0), m)));
    const char *q0 = E(L, "lshr i32 %s, %s", E(L, "add i32 %s, %s", t, E(L, "lshr i32 %s, %s", E(L, "sub i32 %s, %s", x0, t), sh1)), sh2);
    const char *r0 = E(L, "sub i32 %s, %s", x0, E(L, "mul i32 %s, %s", q0, dd));
    const char *fit = E(L, "icmp ult i32 %s, %s", E(L, "add i32 %s, %u", r0, NL - 1), dd);
    fit = E(L, "and i1 %s, %s", fit, E(L, "icmp ule i32 %s, %u", x0, 0xFFFFFFFFu - (NL - 1)));
    fit = E(L, "and i1 %s, %s", fit, E(L, "icmp ne i32 %s, 0", d));
    const char *yes = ll_label(L), *no = ll_label(L), *done = ll_label(L);
    EV(L, "br i1 %s, label %%%s, label %%%s, !prof !6", fit, yes, no);
    ll_place(L, yes);
    const char *vt = lvt(L, "i32");
    const char *a = E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vt,
                      E(L, "insertelement %s poison, i32 %s, i64 0", vt, op == IR_DIV ? q0 : r0), vt, NL);
    if (op == IR_REM) a = E(L, "add %s %s, %s", vt, a, ll_lane_ids(L));
    EV(L, "br label %%%s", done);
    ll_place(L, no);
    const char *b = ll_div_uniform_vec(L, op, s, x, d);
    const char *no_end = L->end_label[L->block];
    EV(L, "br label %%%s", done);
    ll_place(L, done);
    return E(L, "phi %s [ %s, %%%s ], [ %s, %%%s ]", vt, a, yes, b, no_end);
}

static const char *ll_div_uniform_vec(LL *L, u8 op, LSc s, const char *x, const char *d) {
    const char *vt = lvt(L, "i32"), *v64 = lvt(L, "i64"), *st = sc_ty(L, s), *vst = lvt(L, st);
    bool sg = s.sg;
    const char *X = s.bits == 32 ? x : E(L, "%s %s %s to %s", sg ? "sext" : "zext", vst, x, vt);
    const char *D = s.bits == 32 ? d : E(L, "%s %s %s to i32", sg ? "sext" : "zext", st, d);
    const char *is0 = E(L, "icmp eq i32 %s, 0", D);
    const char *ux = X, *ud = D, *neg = NULL;
    if (sg) {   // |x|, |d| as unsigned (|MIN| is 2^31), and whether the quotient is negative
        ll_declare(L, "@llvm.abs.i32", "declare i32 @llvm.abs.i32(i32, i1 immarg)");
        ll_declare(L, "@llvm.abs.v8i32", "declare <8 x i32> @llvm.abs.v8i32(<8 x i32>, i1 immarg)");
        ux = E(L, "call %s @llvm.abs.v8i32(%s %s, i1 false)", vt, vt, X);
        ud = E(L, "call i32 @llvm.abs.i32(i32 %s, i1 false)", D);
        const char *sx = E(L, "xor %s %s, %s", vt, X, E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vt,
                                                         E(L, "insertelement %s poison, i32 %s, i64 0", vt, D), vt, NL));
        neg = E(L, "icmp slt %s %s, zeroinitializer", vt, sx);
    }
    // The multiplier and shifts: uniform, made once per gang (or hoisted by LLVM).
    const char *dd = E(L, "select i1 %s, i32 1, i32 %s", is0, ud);
    ll_declare(L, "@llvm.ctlz.i32", "declare i32 @llvm.ctlz.i32(i32, i1 immarg)");
    const char *l = E(L, "sub i32 32, %s", E(L, "call i32 @llvm.ctlz.i32(i32 %s, i1 false)", E(L, "sub i32 %s, 1", dd)));
    const char *l64 = E(L, "zext i32 %s to i64", l), *d64 = E(L, "zext i32 %s to i64", dd);
    const char *p = E(L, "sub i64 %s, %s", E(L, "shl i64 1, %s", l64), d64);
    const char *m = E(L, "trunc i64 %s to i32", E(L, "add i64 %s, 1", E(L, "udiv i64 %s, %s", E(L, "shl i64 %s, 32", p), d64)));
    const char *sh1 = E(L, "select i1 %s, i32 0, i32 1", E(L, "icmp eq i32 %s, 0", l));
    const char *sh2 = E(L, "select i1 %s, i32 0, i32 %s", E(L, "icmp eq i32 %s, 0", l), E(L, "sub i32 %s, 1", l));
    #define SPLAT32(x) E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vt, E(L, "insertelement %s poison, i32 %s, i64 0", vt, x), vt, NL)
    const char *M64 = E(L, "zext %s %s to %s", vt, SPLAT32(m), v64);
    const char *t = E(L, "trunc %s %s to %s", v64, E(L, "lshr %s %s, splat (i64 32)", v64, E(L, "mul %s %s, %s", v64,
                      E(L, "zext %s %s to %s", vt, ux, v64), M64)), vt);
    const char *q = E(L, "lshr %s %s, %s", vt, E(L, "add %s %s, %s", vt, t, E(L, "lshr %s %s, %s", vt, E(L, "sub %s %s, %s", vt, ux, t), SPLAT32(sh1))),
                      SPLAT32(sh2));
    if (sg) q = E(L, "select <%u x i1> %s, %s %s, %s %s", NL, neg, vt, E(L, "sub %s zeroinitializer, %s", vt, q), vt, q);
    const char *Z = SPLAT32(E(L, "zext i1 %s to i32", is0));
    const char *z = E(L, "icmp ne %s %s, zeroinitializer", vt, Z);
    const char *r;
    if (op == IR_DIV) r = E(L, "select <%u x i1> %s, %s zeroinitializer, %s %s", NL, z, vt, vt, q);
    else r = E(L, "select <%u x i1> %s, %s %s, %s %s", NL, z, vt, X, vt, E(L, "sub %s %s, %s", vt, X, E(L, "mul %s %s, %s", vt, q, SPLAT32(D))));
    #undef SPLAT32
    return s.bits == 32 ? r : E(L, "trunc %s %s to %s", vt, r, vst);
}

// An unsigned value of 32 bits or fewer, widened to 64 (IR_CONVERT): the narrow one, or NULL.
static IrValue ll_widened_u32(LL *L, IrValue v) {
    IrInst *c = &L->f->insts[v];
    if (c->op != IR_CONVERT || !lvy(L, v)) return 0;
    LSc from = lsc(L, lvtype(L, c->a)), to = lsc(L, c->type);
    if (from.k != LK_INT || from.sg || from.bits > 32 || to.k != LK_INT || to.bits != 64 || ecount(L, c->type) != 1) return 0;
    return c->a;
}

// A narrow value as <8 x i32>.
static const char *ll_as_v32(LL *L, IrValue v) {
    LSc s = lsc(L, lvtype(L, v));
    const char *x = lval(L, v, true);
    return s.bits == 32 ? x : E(L, "zext %s %s to <%u x i32>", sc_tyv(L, s, true), x, NL);
}

// Varying i (u32 or narrower, widened) compared with a uniform u64 n, as 32-bit lanes: n is
// either below 2^32 (compare with its low half) or above every i. (Bounds checks and loop
// conditions against len(...): one 32-bit compare, not 64-bit ones lane pair by lane pair.)
static const char *ll_cmp_narrow(LL *L, IrInst *in) {
    IrValue a = ll_widened_u32(L, in->a);
    if (!a || lvy(L, in->b) || lsc(L, lvtype(L, in->b)).k != LK_INT || lsc(L, lvtype(L, in->b)).sg) return NULL;
    const char *vt = lvt(L, "i32"), *bt = lvt(L, "i1");
    const char *n = lval(L, in->b, false);
    const char *big = E(L, "icmp ugt i64 %s, 4294967295", n);
    const char *l32 = E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vt,
                        E(L, "insertelement %s poison, i32 %s, i64 0", vt, E(L, "trunc i64 %s to i32", n)), vt, NL);
    (void)bt;
    // A wide mask (ll_wide): the caller takes it as such.
    const char *B = E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vt,
                      E(L, "insertelement %s poison, i32 %s, i64 0", vt, E(L, "select i1 %s, i32 -1, i32 0", big)), vt, NL);
    static const char *pred[] = { "eq", "ne", "ult", "ule", "ugt", "uge" };
    const char *c = E(L, "sext <%u x i1> %s to %s", NL, E(L, "icmp %s %s %s, %s", pred[in->op - IR_EQ], vt, ll_as_v32(L, a), l32), vt);
    // i < n, i <= n, i != n hold when n is big; i > n, i >= n, i == n do not.
    if (in->op == IR_LT || in->op == IR_LE || in->op == IR_NE) return E(L, "or %s %s, %s", vt, c, B);
    return E(L, "and %s %s, %s", vt, c, E(L, "xor %s %s, splat (i32 -1)", vt, B));
}

// ---------------------------------------------------------------------------
// Linear indices, as the x86 backend tracks them (n2_note_lane0): lane k of global_id.x
// (in a workgroup whose x size is a multiple of the gang), local_id.x and lane_id, and of
// such a value plus or minus a uniform one, or converted to the same or a narrower integer, is
// lane 0's + k, wrapped to the type. Lane 0's value is a scalar (or NULL: not linear). Code
// takes a fast path when lane 0 + 7 does not wrap: one compare for a bounds check, lane 0's
// address for a contiguous access.
static const char *ll_lane0(LL *L, IrValue v, u32 depth) {
    IrFunc *f = L->f;
    IrInst *in = &f->insts[v];
    if (!v || depth > 8 || !lvy(L, v) || f->kind != FK_KERNEL) return NULL;
    LSc s = lsc(L, in->type);
    if (s.k != LK_INT || ecount(L, in->type) != 1) return NULL;
    switch ((IrOp)in->op) {
    case IR_LANE_ID: return s.bits == 32 ? "0" : NULL;
    case IR_EXTRACT: {
        IrInst *src = &f->insts[in->a];
        if ((src->op != IR_GLOBAL_ID && src->op != IR_LOCAL_ID) || in->imm != 0 || s.bits != 32) return NULL;
        if (!f->group[0] || f->group[0] % NL) return NULL;   // (lanes of a gang: consecutive x)
        i32 base = src->op == IR_GLOBAL_ID ? CTX_OFF(global_id) : CTX_OFF(local_id);
        return E(L, "load i32, ptr %s, align 4", ll_ctx_field(L, base));
    }
    case IR_ADD: case IR_SUB: {
        bool av = lvy(L, in->a), bv = lvy(L, in->b);
        if (av == bv || (in->op == IR_SUB && bv)) return NULL;   // exactly one varying; u - i goes down
        IrValue lin = av ? in->a : in->b, u = av ? in->b : in->a;
        LSc su = lsc(L, lvtype(L, u));
        if (su.k != LK_INT || su.bits != s.bits) return NULL;
        const char *a = ll_lane0(L, lin, depth + 1);
        if (!a) return NULL;
        return E(L, "%s %s %s, %s", in->op == IR_ADD ? "add" : "sub", sc_ty(L, s), a, lval(L, u, false));
    }
    case IR_CONVERT: case IR_BITCAST: {
        if (in->op == IR_CONVERT && in->imm == CONV_SAT) return NULL;
        LSc sa = lsc(L, lvtype(L, in->a));
        if (sa.k != LK_INT || sa.bits < s.bits || ecount(L, lvtype(L, in->a)) != 1) return NULL;   // (widening: lanes may have wrapped)
        const char *a = ll_lane0(L, in->a, depth + 1);
        if (!a) return NULL;
        return sa.bits == s.bits ? a : E(L, "trunc %s %s to %s", sc_ty(L, sa), a, sc_ty(L, s));
    }
    default:
        return NULL;
    }
}

// Whether ll_lane0 would find lane 0's value (without emitting anything).
static bool ll_linear(LL *L, IrValue v, u32 depth) {
    IrFunc *f = L->f;
    IrInst *in = &f->insts[v];
    if (!v || depth > 8 || !lvy(L, v) || f->kind != FK_KERNEL) return false;
    LSc s = lsc(L, in->type);
    if (s.k != LK_INT || ecount(L, in->type) != 1) return false;
    switch ((IrOp)in->op) {
    case IR_LANE_ID: return s.bits == 32;
    case IR_EXTRACT: {
        IrInst *src = &f->insts[in->a];
        return (src->op == IR_GLOBAL_ID || src->op == IR_LOCAL_ID) && in->imm == 0 && s.bits == 32 && f->group[0] && f->group[0] % NL == 0;
    }
    case IR_ADD: case IR_SUB: {
        bool av = lvy(L, in->a), bv = lvy(L, in->b);
        if (av == bv || (in->op == IR_SUB && bv)) return false;
        IrValue lin = av ? in->a : in->b, u = av ? in->b : in->a;
        LSc su = lsc(L, lvtype(L, u));
        return su.k == LK_INT && su.bits == s.bits && ll_linear(L, lin, depth + 1);
    }
    case IR_CONVERT: case IR_BITCAST: {
        if (in->op == IR_CONVERT && in->imm == CONV_SAT) return false;
        LSc sa = lsc(L, lvtype(L, in->a));
        return sa.k == LK_INT && sa.bits >= s.bits && ecount(L, lvtype(L, in->a)) == 1 && ll_linear(L, in->a, depth + 1);
    }
    default:
        return false;
    }
}

// For a linear index with lane 0's value x: whether lanes 0 to 7 are x to x + 7 without
// wrapping (and not negative), and x as an i64.
static const char *ll_lane0_nowrap(LL *L, IrValue idx, const char *x, const char **x64) {
    LSc s = lsc(L, lvtype(L, idx));
    const char *t = sc_ty(L, s);
    *x64 = to_i64(L, x, s, false);
    if (s.sg) {
        const char *pos = E(L, "icmp sge %s %s, 0", t, x);
        return E(L, "and i1 %s, %s", pos, E(L, "icmp sle %s %s, %lld", t, x, (long long)(imax_of(s) - (NL - 1))));
    }
    return E(L, "icmp ule %s %s, %llu", t, x, (unsigned long long)((s.bits >= 64 ? UINT64_MAX : (1ull << s.bits) - 1) - (NL - 1)));
}

// A dense access (ll_dense) through a linear index: lane 0's address from lane 0's index when
// the lanes do not wrap, else from the first lane on (ll_contiguous_base). NULL: not linear.
static const char *ll_dense_base(LL *L, IrInst *in, const char *ptrs, const char *mask, TypeId type) {
    IrInst *ea = &L->f->insts[in->a];
    if (lvy(L, ea->a)) return NULL;
    const char *x = ll_lane0(L, ea->b, 0), *x64;
    if (!x) return NULL;
    u64 es = type_size(L->c, type_get(L->t, ea->type)->elem);
    const char *ok = ll_lane0_nowrap(L, ea->b, x, &x64);
    const char *fast = E(L, "getelementptr [%llu x i8], ptr %s, i64 %s", (unsigned long long)es, lval(L, ea->a, false), x64);
    const char *yes = ll_label(L), *no = ll_label(L), *done = ll_label(L);
    EV(L, "br i1 %s, label %%%s, label %%%s, !prof !6", ok, yes, no);
    ll_place(L, no);
    if (!ptrs) {   // (a lazy element address: its 8 addresses, here only)
        LSc si = lsc(L, lvtype(L, ea->b));
        ptrs = E(L, "getelementptr [%llu x i8], ptr %s, <%u x i64> %s", (unsigned long long)es, lval(L, ea->a, false), NL,
                 to_i64(L, lval(L, ea->b, true), si, true));
    }
    const char *slow = ll_contiguous_base(L, ptrs, mask, mem_bytes(lsc(L, type)));
    const char *no_end = L->end_label[L->block];
    EV(L, "br label %%%s", done);
    ll_place(L, yes);
    EV(L, "br label %%%s", done);
    ll_place(L, done);
    return E(L, "phi ptr [ %s, %%%s ], [ %s, %%%s ]", fast, yes, slow, no_end);
}

static bool ll_masked_uniform(LL *L, IrInst *in) {
    IrFunc *f = L->f;
    return in->c && f->kind != FK_FN && !(f->kind == FK_KERNEL && f->insts[in->c].op == IR_ENTRY_MASK);
}

// A bounds check (IR_BOUNDS): fails at the first lane on whose index is not below the length.
static void ll_bounds(LL *L, IrInst *in) {
    IrFunc *f = L->f;
    bool iv = lvy(L, in->a), nv = lvy(L, in->b);
    bool any_v = iv || nv;
    LSc si = lsc(L, lvtype(L, in->a));
    IrValue narrow = !iv || si.k != LK_INT ? 0 : !si.sg && si.bits <= 32 ? in->a : ll_widened_u32(L, in->a);
    if (narrow && !nv) {
        // A varying u32 index (or one widened from it), a uniform length: 32-bit lanes (ll_cmp_narrow).
        const char *n = lval(L, in->b, false), *vt = lvt(L, "i32"), *x = ll_as_v32(L, narrow);
        const char *l32 = E(L, "shufflevector %s %s, %s poison, <%u x i32> zeroinitializer", vt,
                            E(L, "insertelement %s poison, i32 %s, i64 0", vt, E(L, "trunc i64 %s to i32", n)), vt, NL);
        const char *small = E(L, "icmp ule i64 %s, 4294967295", n);
        const char *bad = E(L, "icmp uge %s %s, %s", vt, x, l32);
        bad = E(L, "and <%u x i1> %s, %s", NL, bad, ll_mask(L, in->c));
        const char *lane = ll_first_lane(L, bad);
        const char *any = E(L, "and i1 %s, %s", E(L, "icmp ult i32 %s, %u", lane, NL), small);
        const char *fl = ll_label(L), *ok = ll_label(L);
        EV(L, "br i1 %s, label %%%s, label %%%s, !prof !0", any, fl, ok);
        ll_place(L, fl);
        const char *ia = E(L, "zext i32 %s to i64", E(L, "extractelement %s %s, i32 %s", vt, x, lane));
        ll_fail_if(L, "true", LANE_FAIL_BOUNDS, in->node, lane, ia, n);
        EV(L, "unreachable");
        ll_place(L, ok);
        return;
    }
    const char *idx = to_i64(L, lval(L, in->a, any_v), si, any_v);
    const char *len = lval(L, in->b, any_v);
    const char *it = any_v ? lvt(L, "i64") : "i64";
    const char *bad = E(L, "icmp uge %s %s, %s", it, idx, len);
    if (any_v) {
        bad = E(L, "and <%u x i1> %s, %s", NL, bad, ll_mask(L, in->c));
        const char *lane = ll_first_lane(L, bad);
        const char *any = E(L, "icmp ult i32 %s, %u", lane, NL);
        // The failure block reads the lane's index and length.
        const char *fl = ll_label(L), *ok = ll_label(L);
        EV(L, "br i1 %s, label %%%s, label %%%s, !prof !0", any, fl, ok);
        ll_place(L, fl);
        const char *ia = E(L, "extractelement <%u x i64> %s, i32 %s", NL, idx, lane);
        const char *ib = E(L, "extractelement <%u x i64> %s, i32 %s", NL, len, lane);
        ll_fail_if(L, "true", LANE_FAIL_BOUNDS, in->node, lane, ia, ib);
        EV(L, "unreachable");
        ll_place(L, ok);
    } else {
        if (in->c && f->kind != FK_FN) bad = E(L, "and i1 %s, %s", bad, ll_any(L, lval(L, in->c, true)));
        const char *lane = "0";
        if (in->c && f->kind != FK_FN) {
            // the first lane on (the interpreter reports the lowest one)
            lane = ll_first_lane(L, lval(L, in->c, true));
        }
        ll_fail_if(L, bad, LANE_FAIL_BOUNDS, in->node, lane, idx, len);
    }
}

// Instructions on memory values (ll_mem). True when handled.
static bool ll_mem_inst(LL *L, IrValue v) {
    IrFunc *f = L->f;
    IrInst *in = &f->insts[v];
    bool rm = ll_mem(L, v);
    const char *R = NULL;
    switch ((IrOp)in->op) {
    case IR_LOAD: {
        if (!rm || lvy(L, in->a)) return false;
        u64 size = type_size(L->c, in->type);
        const char *p = lval(L, in->a, false);
        R = ll_mem_new(L, in->type);
        if (ll_masked_uniform(L, in)) {
            const char *any = ll_any(L, lval(L, in->c, true));
            const char *yes = ll_label(L), *no = ll_label(L), *done = ll_label(L);
            EV(L, "br i1 %s, label %%%s, label %%%s", any, yes, no);
            ll_place(L, yes);
            ll_memcpy(L, R, p, size);
            EV(L, "br label %%%s", done);
            ll_place(L, no);
            ll_memzero(L, R, size);
            EV(L, "br label %%%s", done);
            ll_place(L, done);
        } else {
            ll_memcpy(L, R, p, size);
        }
    } break;
    case IR_STORE: {
        if (!ll_mem(L, in->b) || lvy(L, in->a)) return false;
        u64 size = type_size(L->c, lvtype(L, in->b));
        const char *p = lval(L, in->a, false), *x = lval_mem(L, in->b);
        if (ll_masked_uniform(L, in)) {
            const char *any = ll_any(L, lval(L, in->c, true));
            const char *yes = ll_label(L), *done = ll_label(L);
            EV(L, "br i1 %s, label %%%s, label %%%s", any, yes, done);
            ll_place(L, yes);
            ll_memcpy(L, p, x, size);
            EV(L, "br label %%%s", done);
            ll_place(L, done);
        } else {
            ll_memcpy(L, p, x, size);
        }
    } return true;
    case IR_EXTRACT: {
        if (!ll_mem(L, in->a)) return false;
        TypeId at = lvtype(L, in->a), mt = member_type_ll(L, at, in->imm);
        if (!type_size(L->c, mt)) { L->vname[v] = "zeroinitializer"; return true; }   // (a void member)
        const char *q = ll_gep(L, lval_mem(L, in->a), ll_member_off(L, at, in->imm));
        if (rm) R = q;   // (a part of a value never written)
        else {
            R = mem_load(L, q, mt);
            if (lvy(L, v)) R = ll_bcast(L, R, in->type);
        }
    } break;
    case IR_INSERT: {
        if (!rm) return false;
        TypeId at = lvtype(L, in->a), mt = member_type_ll(L, at, in->imm);
        R = ll_mem_new(L, in->type);
        ll_memcpy(L, R, lval_mem(L, in->a), type_size(L->c, at));
        const char *q = ll_gep(L, R, ll_member_off(L, at, in->imm));
        if (!type_size(L->c, mt)) {}   // (a void member)
        else if (ll_big(L, mt)) ll_memcpy(L, q, lval_mem(L, in->b), type_size(L->c, mt));
        else mem_store(L, q, lval(L, in->b, false), mt);
    } break;
    case IR_MAKE: {
        if (!rm) return false;
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        R = ll_mem_new(L, in->type);
        ll_memzero(L, R, type_size(L->c, in->type));
        for (u32 j = 0; j < n; j++) {
            if (!items[j]) continue;
            TypeId mt = member_type_ll(L, in->type, j);
            if (!type_size(L->c, mt)) continue;   // (a void member)
            const char *q = ll_gep(L, R, ll_member_off(L, in->type, j));
            if (ll_big(L, mt)) ll_memcpy(L, q, lval_mem(L, items[j]), type_size(L->c, mt));
            else mem_store(L, q, lval(L, items[j], false), mt);
        }
    } break;
    case IR_SELECT: {
        if (!rm || lvy(L, in->a)) return false;
        R = E(L, "select i1 %s, ptr %s, ptr %s", lval(L, in->a, false), lval_mem(L, in->b), lval_mem(L, in->c));
    } break;
    case IR_EXTRACT_DYN: case IR_INSERT_DYN: {
        // Out of range reads zeros and writes nothing.
        if (!ll_mem(L, in->a) || (in->op == IR_INSERT_DYN && !rm)) return false;
        TypeId at = lvtype(L, in->a), mt = member_type_ll(L, at, 0);
        u32 n = member_count_ll(L, at);
        u64 es = type_size(L->c, mt);
        bool iv = lvy(L, in->b);
        LSc si = lsc(L, lvtype(L, in->b));
        const char *idx = to_i64(L, lval(L, in->b, iv), si, iv);
        const char *base = lval_mem(L, in->a);
        if (in->op == IR_EXTRACT_DYN && iv) {
            // A lane at a time: member idx[k] of the one value.
            const char *r = "zeroinitializer", *ut = ll_ty(L, mt, false);
            for (u32 k = 0; k < NL; k++) {
                const char *ik = E(L, "extractelement <%u x i64> %s, i32 %u", NL, idx, k);
                const char *ok = E(L, "icmp ult i64 %s, %u", ik, n);
                const char *cl = E(L, "select i1 %s, i64 %s, i64 0", ok, ik);
                const char *q = E(L, "getelementptr [%llu x i8], ptr %s, i64 %s", (unsigned long long)es, base, cl);
                const char *u = E(L, "select i1 %s, %s %s, %s zeroinitializer", ok, ut, mem_load(L, q, mt), ut);
                r = ll_set_lane(L, r, mt, k, u);
            }
            R = r;
            break;
        }
        if (iv) return false;
        const char *ok = E(L, "icmp ult i64 %s, %u", idx, n);
        const char *cl = E(L, "select i1 %s, i64 %s, i64 0", ok, idx);
        if (in->op == IR_EXTRACT_DYN) {
            const char *q = E(L, "getelementptr [%llu x i8], ptr %s, i64 %s", (unsigned long long)es, base, cl);
            if (rm) {
                const char *z = ll_mem_new(L, mt);
                lb_printf(&L->entry, "  call void @llvm.memset.p0.i64(ptr %s, i8 0, i64 %llu, i1 false)\n", z, (unsigned long long)es);
                R = ll_mem_new(L, mt);
                ll_memcpy(L, R, E(L, "select i1 %s, ptr %s, ptr %s", ok, q, z), es);
            } else {
                const char *ut = ll_ty(L, mt, false);
                R = E(L, "select i1 %s, %s %s, %s zeroinitializer", ok, ut, mem_load(L, q, mt), ut);
                if (lvy(L, v)) R = ll_bcast(L, R, in->type);
            }
        } else {
            R = ll_mem_new(L, in->type);
            ll_memcpy(L, R, base, type_size(L->c, at));
            const char *q = E(L, "getelementptr [%llu x i8], ptr %s, i64 %s", (unsigned long long)es, R, cl);
            if (ll_big(L, mt)) {
                ll_memmove(L, q, E(L, "select i1 %s, ptr %s, ptr %s", ok, lval_mem(L, in->c), q), es);
            } else {
                const char *ut = ll_ty(L, mt, false);
                const char *x = E(L, "select i1 %s, %s %s, %s %s", ok, ut, lval(L, in->c, false), ut, mem_load(L, q, mt));
                mem_store(L, q, x, mt);
            }
        }
    } break;
    default:
        return false;
    }
    L->vname[v] = R;
    return true;
}

static void ll_inst(LL *L, IrValue v) {
    IrFunc *f = L->f;
    IrInst *in = &f->insts[v];
    L->cur_node = in->node;
    bool V = lvy(L, v);
    const char *R = NULL;   // the result
    bool rmem = false;      // R is already a memory value's pointer
    bool rw = false;        // R is already a wide mask (ll_wide)
    if (ll_mem_inst(L, v)) return;
    const char *rty = in->type && in->type != L->t->t_void ? ll_ty(L, in->type, V) : "void";
    switch ((IrOp)in->op) {
    case IR_NOP: case IR_CONST: case IR_UNDEF: case IR_PARAM: case IR_ENTRY_MASK: case IR_LANE_ID: case IR_LANE_COUNT:
    case IR_PHI:
        return;
    case IR_GLOBAL_ID: case IR_LOCAL_ID: case IR_GROUP_ID: case IR_GROUP_COUNT:
        R = ll_kernel_id(L, in, V);
        break;
    case IR_SUBGROUP_ID:
        R = E(L, "load i32, ptr %s, align 4", ll_ctx_field(L, CTX_OFF(subgroup)));
        if (V) R = ll_bcast(L, R, in->type);
        break;
    case IR_STAGE_IN: case IR_DEMOTE:
        ll_fail(L, in->node, "vertex and fragment stages");
        return;
    case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL:
    case IR_AND: case IR_OR: case IR_XOR: case IR_SHL: case IR_SHR: case IR_EQ: case IR_NE: case IR_LT: case IR_LE:
    case IR_GT: case IR_GE: {
        TypeId at = lvtype(L, in->a), bt = lvtype(L, in->b);
        LSc sa = lsc(L, eelem(L, at)), sb = lsc(L, eelem(L, bt));
        u32 n = ecount(L, at);
        bool b_scalar = ecount(L, bt) == 1 && n > 1;
        if (V && n == 1 && sa.k == LK_BOOL && (in->op == IR_AND || in->op == IR_OR || in->op == IR_XOR || in->op == IR_EQ || in->op == IR_NE)) {
            const char *A = lval_w(L, in->a), *B = lval_w(L, in->b);
            const char *op = in->op == IR_AND ? "and" : in->op == IR_OR ? "or" : "xor";
            R = E(L, "%s <8 x i32> %s, %s", op, A, B);
            if (in->op == IR_EQ) R = E(L, "xor <8 x i32> %s, splat (i32 -1)", R);
            rw = true;
            break;
        }
        if (V && n == 1 && in->op >= IR_EQ && in->op <= IR_GE && (R = ll_cmp_narrow(L, in)) != NULL) { rw = true; break; }
        if (V && (in->op == IR_DIV || in->op == IR_REM) && n == 1 && sa.k == LK_INT && sb.k == LK_INT && sa.bits <= 32 && !lvy(L, in->b)) {
            R = ll_div_uniform(L, in->op, sa, in->a, int_resize(L, lval(L, in->b, false), sb, sa, false));
            break;
        }
        const char *A = lval(L, in->a, V), *B = lval(L, in->b, V);
        // The second operand as the first's type (shifts may differ): only shifts take it as is.
        R = "zeroinitializer";
        for (u32 e = 0; e < n; e++) {
            const char *x = eget(L, A, at, V, e);
            const char *y = b_scalar ? B : eget(L, B, bt, V, e);
            if (in->op != IR_SHL && in->op != IR_SHR && sb.k == LK_INT && sa.k == LK_INT && sb.bits != sa.bits) y = int_resize(L, y, sb, sa, V);
            const char *r = ll_binop(L, in->op, sa, sb, V, x, y);
            R = n > 1 ? eset(L, R, in->type, V, e, r) : r;
        }
    } break;
    case IR_NEG: case IR_NOT: {
        TypeId at = lvtype(L, in->a);
        LSc s = lsc(L, eelem(L, at));
        u32 n = ecount(L, at);
        if (V && n == 1 && s.k == LK_BOOL) {
            R = E(L, "xor <8 x i32> %s, splat (i32 -1)", lval_w(L, in->a));
            rw = true;
            break;
        }
        const char *A = lval(L, in->a, V), *t = sc_tyv(L, s, V);
        R = "zeroinitializer";
        for (u32 e = 0; e < n; e++) {
            const char *x = eget(L, A, at, V, e), *r;
            if (s.k == LK_FLOAT) r = E(L, "fneg %s %s", t, x);
            else if (s.k == LK_BOOL) r = E(L, "xor %s %s, %s", t, x, splat_lit(L, s, V, "true"));
            else if (in->op == IR_NEG) r = E(L, "sub %s zeroinitializer, %s", t, x);
            else r = E(L, "xor %s %s, %s", t, x, int_lit(L, s, V, -1));
            R = n > 1 ? eset(L, R, in->type, V, e, r) : r;
        }
    } break;
    case IR_MATMUL: {
        TypeId at = lvtype(L, in->a), bt = lvtype(L, in->b);
        const Type ta = *type_get(L->t, at), tb = *type_get(L->t, bt);
        LSc s = lsc(L, ta.elem);
        const char *t = sc_tyv(L, s, V);
        u32 a_rows = ta.kind == TY_MATRIX ? ta.bits : 1, a_cols = (u32)ta.count;
        u32 b_rows = tb.kind == TY_MATRIX ? tb.bits : (u32)tb.count, b_cols = tb.kind == TY_MATRIX ? (u32)tb.count : 1;
        const char *A = lval(L, in->a, V), *B = lval(L, in->b, V);
        R = "zeroinitializer";
        TypeId rt = in->type;
        for (u32 c = 0; c < b_cols; c++) {
            for (u32 r = 0; r < a_rows; r++) {
                const char *acc = NULL;
                for (u32 j = 0; j < a_cols; j++) {
                    const char *x = eget(L, A, at, V, j * a_rows + r), *y = eget(L, B, bt, V, c * b_rows + j);
                    const char *p = E(L, "fmul %s %s, %s", t, x, y);
                    acc = acc ? E(L, "fadd %s %s, %s", t, acc, p) : E(L, "fadd %s %s, %s", t, V ? "zeroinitializer" : "0.0", p);
                }
                if (V && acc && !strncmp(acc, "%", 1)) {}
                R = ecount(L, rt) > 1 ? eset(L, R, rt, V, c * a_rows + r, acc) : acc;
            }
        }
    } break;
    case IR_CONVERT: {
        TypeId at = lvtype(L, in->a);
        LSc fs = lsc(L, eelem(L, at)), ts = lsc(L, eelem(L, in->type));
        u32 n = ecount(L, in->type);
        const char *A = lval(L, in->a, V);
        R = "zeroinitializer";
        for (u32 e = 0; e < n; e++) {
            const char *r = ll_convert(L, eget(L, A, at, V, e), fs, ts, in->imm, V);
            R = n > 1 ? eset(L, R, in->type, V, e, r) : r;
        }
    } break;
    case IR_BITCAST:
        R = ll_bitcast(L, in, V);
        break;
    case IR_SPLAT: {
        const char *A = lval(L, in->a, V);
        u32 n = ecount(L, in->type);
        R = "zeroinitializer";
        for (u32 e = 0; e < n; e++) R = eset(L, R, in->type, V, e, A);
    } break;
    case IR_BITS_GET: case IR_BITS_SET: {
        LSc sb = lsc(L, lvtype(L, in->a));
        IrValue offv = in->op == IR_BITS_GET ? in->b : in->c;
        LSc so = lsc(L, lvtype(L, offv));
        LSc sr = lsc(L, in->type), s64 = { LK_INT, 0, 64 };
        const char *it = sc_tyv(L, s64, V), *bt = V ? lvt(L, "i1") : "i1";
        u64 wmask = in->imm >= 64 ? UINT64_MAX : (1ull << in->imm) - 1;
        const char *wm = int_lit(L, s64, V, (i64)wmask);
        const char *base = to_i64(L, lval(L, in->a, V), (LSc){ sb.k, 0, sb.bits }, V);
        const char *off = to_i64(L, lval(L, offv, V), so, V);
        const char *big = E(L, "icmp uge %s %s, %s", it, off, int_lit(L, s64, V, 64));
        const char *sh = E(L, "select %s %s, %s zeroinitializer, %s %s", bt, big, it, it, off);
        if (in->op == IR_BITS_GET) {
            const char *r = E(L, "and %s %s, %s", it, E(L, "lshr %s %s, %s", it, base, sh), wm);
            r = E(L, "select %s %s, %s zeroinitializer, %s %s", bt, big, it, it, r);
            R = from_i64(L, r, sr, V);
        } else {
            LSc sx = lsc(L, lvtype(L, in->b));
            const char *x = E(L, "and %s %s, %s", it, to_i64(L, lval(L, in->b, V), sx, V), wm);
            const char *m = E(L, "select %s %s, %s zeroinitializer, %s %s", bt, big, it, it, E(L, "shl %s %s, %s", it, wm, sh));
            const char *xs = E(L, "and %s %s, %s", it, E(L, "shl %s %s, %s", it, x, sh), m);
            const char *nm = E(L, "xor %s %s, %s", it, m, int_lit(L, s64, V, -1));
            R = from_i64(L, E(L, "or %s %s, %s", it, E(L, "and %s %s, %s", it, base, nm), xs), sr, V);
        }
    } break;
    case IR_CONCAT: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        LSc s64 = { LK_INT, 0, 64 };
        const char *it = sc_tyv(L, s64, V);
        const char *r = int_lit(L, s64, V, 0);
        for (u32 j = 0; j < n; j++) {
            LSc s = lsc(L, lvtype(L, items[j]));
            const char *x = to_i64(L, lval(L, items[j], V), (LSc){ s.k, 0, s.bits }, V);
            r = s.bits >= 64 ? x : E(L, "or %s %s, %s", it, E(L, "shl %s %s, %s", it, r, int_lit(L, s64, V, s.bits)), x);
        }
        R = from_i64(L, r, lsc(L, in->type), V);
    } break;
    case IR_EXTRACT:
        R = E(L, "extractvalue %s %s, %u", ll_ty(L, lvtype(L, in->a), V), lval(L, in->a, V), in->imm);
        break;
    case IR_INSERT: {
        TypeId at = lvtype(L, in->a);
        R = E(L, "insertvalue %s %s, %s %s, %u", ll_ty(L, at, V), lval(L, in->a, V), ll_ty(L, member_type_ll(L, at, in->imm), V),
              lval(L, in->b, V), in->imm);
    } break;
    case IR_EXTRACT_DYN: case IR_INSERT_DYN: {
        // A run-time index: out of range reads zeros and writes nothing. A chain of selects.
        TypeId at = lvtype(L, in->a);
        u32 n = member_count_ll(L, at);
        TypeId mt = member_type_ll(L, at, 0);
        LSc si = lsc(L, lvtype(L, in->b));
        bool iv = lvy(L, in->b);
        const char *A = lval(L, in->a, V), *aty = ll_ty(L, at, V);
        const char *idx = to_i64(L, lval(L, in->b, iv), si, iv);
        const char *it = iv ? lvt(L, "i64") : "i64";
        if (n > 64) { R = ll_dyn_big(L, in, A, aty, mt, idx, iv, V); break; }
        if (in->op == IR_EXTRACT_DYN) {
            R = "zeroinitializer";
            for (u32 i = 0; i < n; i++) {
                const char *c = E(L, "icmp eq %s %s, %s", it, idx, int_lit(L, (LSc){ LK_INT, 0, 64 }, iv, i));
                const char *e = E(L, "extractvalue %s %s, %u", aty, A, i);
                R = ll_select(L, c, iv, e, R, mt, V);
            }
        } else {
            const char *X = lval(L, in->c, V);
            R = A;
            for (u32 i = 0; i < n; i++) {
                const char *c = E(L, "icmp eq %s %s, %s", it, idx, int_lit(L, (LSc){ LK_INT, 0, 64 }, iv, i));
                const char *e = E(L, "extractvalue %s %s, %u", aty, A, i);
                const char *s = ll_select(L, c, iv, X, e, mt, V);
                R = E(L, "insertvalue %s %s, %s %s, %u", aty, R, ll_ty(L, mt, V), s, i);
            }
        }
    } break;
    case IR_MAKE: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        R = "zeroinitializer";
        for (u32 j = 0; j < n; j++) {
            if (!items[j]) continue;
            TypeId mt = member_type_ll(L, in->type, j);
            R = E(L, "insertvalue %s %s, %s %s, %u", rty, R, ll_ty(L, mt, V), lval(L, items[j], V), j);
        }
    } break;
    case IR_SWIZZLE: {
        TypeId at = lvtype(L, in->a);
        const char *A = lval(L, in->a, V);
        u32 count = in->imm & 15;
        bool vec = type_kind(L->t, in->type) == TY_VECTOR;
        R = "zeroinitializer";
        for (u32 j = 0; j < count; j++) {
            u32 comp = (in->imm >> (4 + 2 * j)) & 3;
            const char *x = E(L, "extractvalue %s %s, %u", ll_ty(L, at, V), A, comp);
            R = vec ? E(L, "insertvalue %s %s, %s %s, %u", rty, R, ll_ty(L, type_get(L->t, at)->elem, V), x, j) : x;
        }
    } break;
    case IR_SELECT: {
        TypeId mt = lvtype(L, in->a);
        bool mv = lvy(L, in->a);
        if (type_kind(L->t, mt) == TY_VECTOR) {
            u32 n = ecount(L, mt);
            const char *M = lval(L, in->a, V), *X = lval(L, in->b, V), *Y = lval(L, in->c, V);
            R = "zeroinitializer";
            TypeId et = eelem(L, in->type);
            for (u32 e = 0; e < n; e++) {
                const char *s = ll_select(L, eget(L, M, mt, V, e), V, eget(L, X, in->type, V, e), eget(L, Y, in->type, V, e), et, V);
                R = eset(L, R, in->type, V, e, s);
            }
        } else if (mv && ll_scalar(L, in->type)) {
            const char *W = lval_w(L, in->a);
            if (ll_wide(L, v)) {
                R = ll_blend_w(L, W, lval_w(L, in->b), lval_w(L, in->c), "<8 x i32>");
                rw = true;
            } else {
                R = ll_blend_w(L, W, lval(L, in->b, true), lval(L, in->c, true), ll_ty(L, in->type, true));
            }
        } else {
            R = ll_select(L, lval(L, in->a, mv), mv, lval(L, in->b, V), lval(L, in->c, V), in->type, V);
        }
    } break;
    case IR_SLICE_MAKE: {
        const char *p = lval(L, in->a, V), *n = lval(L, in->b, V);
        const char *pt = V ? lvt(L, "ptr") : "ptr", *nt = V ? lvt(L, "i64") : "i64";
        R = E(L, "insertvalue %s zeroinitializer, %s %s, 0", rty, pt, p);
        R = E(L, "insertvalue %s %s, %s %s, 1", rty, R, nt, n);
    } break;
    case IR_SLICE_PTR: case IR_SLICE_LEN:
        R = E(L, "extractvalue %s %s, %u", ll_ty(L, lvtype(L, in->a), V), lval(L, in->a, V), in->op == IR_SLICE_LEN ? 1 : 0);
        break;
    case IR_ELEM_ADDR: {
        if (L->lazy_ea && L->lazy_ea[v]) return;   // (made where needed: ll_dense_base)
        u64 es = type_size(L->c, type_get(L->t, in->type)->elem);
        bool iv = lvy(L, in->b), pv = lvy(L, in->a);
        LSc si = lsc(L, lvtype(L, in->b));
        const char *idx = to_i64(L, lval(L, in->b, iv), si, iv);
        const char *p = lval(L, in->a, pv);
        R = E(L, "getelementptr [%llu x i8], %s %s, %s %s", (unsigned long long)es, pv ? lvt(L, "ptr") : "ptr", p, iv ? lvt(L, "i64") : "i64", idx);
        if (V && !pv && !iv) R = ll_bcast(L, R, in->type);
    } break;
    case IR_FIELD_ADDR: {
        bool pv = lvy(L, in->a);
        R = E(L, "getelementptr i8, %s %s, i64 %u", pv ? lvt(L, "ptr") : "ptr", lval(L, in->a, pv), in->imm);
        if (V && !pv) R = ll_bcast(L, R, in->type);
    } break;
    case IR_LOAD: {
        bool pv = lvy(L, in->a);
        if (!V || !pv) {
            // One address: a load when any lane is on (0 under an empty mask).
            const char *p = lval(L, in->a, false);
            if (in->c && f->kind != FK_FN && !(f->kind == FK_KERNEL && f->insts[in->c].op == IR_ENTRY_MASK)) {
                const char *any = ll_any(L, lval(L, in->c, true));
                const char *yes = ll_label(L), *done = ll_label(L), *from = L->end_label[L->block];
                EV(L, "br i1 %s, label %%%s, label %%%s", any, yes, done);
                ll_place(L, yes);
                const char *x = mem_load(L, p, in->type);
                const char *yes_end = L->end_label[L->block];
                EV(L, "br label %%%s", done);
                ll_place(L, done);
                R = E(L, "phi %s [ %s, %%%s ], [ zeroinitializer, %%%s ]", ll_ty(L, in->type, false), x, yes_end, from);
            } else {
                R = mem_load(L, p, in->type);
            }
            if (V) R = ll_bcast(L, R, in->type);
        } else {
            bool dense = ll_dense(L, in, in->type);
            bool lazy = L->lazy_ea[in->a];
            const char *P = lazy ? NULL : lval(L, in->a, true), *M = ll_mask(L, in->c);
            R = mem_gather_at(L, P, M, in->type, dense, dense ? ll_dense_base(L, in, P, M, in->type) : NULL);
        }
    } break;
    case IR_STORE: {
        TypeId xt = lvtype(L, in->b);
        bool per_lane = lvy(L, in->a) || lvy(L, in->b);
        if (!per_lane) {
            const char *p = lval(L, in->a, false), *x = lval(L, in->b, false);
            if (in->c && f->kind != FK_FN && !(f->kind == FK_KERNEL && f->insts[in->c].op == IR_ENTRY_MASK)) {
                const char *any = ll_any(L, lval(L, in->c, true));
                const char *yes = ll_label(L), *done = ll_label(L);
                EV(L, "br i1 %s, label %%%s, label %%%s", any, yes, done);
                ll_place(L, yes);
                mem_store(L, p, x, xt);
                EV(L, "br label %%%s", done);
                ll_place(L, done);
            } else {
                mem_store(L, p, x, xt);
            }
        } else {
            bool dense = lvy(L, in->a) && ll_dense(L, in, xt);
            bool lazy = L->lazy_ea[in->a];
            const char *P = lazy ? NULL : lval(L, in->a, true), *X = lval(L, in->b, true), *M = ll_mask(L, in->c);
            mem_scatter_at(L, P, X, M, xt, dense, dense ? ll_dense_base(L, in, P, M, xt) : NULL);
        }
    } return;
    case IR_ALLOCA: {
        // Frame memory, zeroed at entry (the interpreter's frames start zeroed); varying: one per lane.
        u64 es = type_size(L->c, type_get(L->t, in->type)->elem);
        u64 n = V ? NL : 1;
        const char *mem = ll_entry_alloca(L, es * n + 16, 16);
        lb_printf(&L->entry, "  call void @llvm.memset.p0.i64(ptr %s, i8 0, i64 %llu, i1 false)\n", mem, (unsigned long long)(es * n));
        L->vname[v] = ls(L, "%%v%u", v);
        if (!V) { lb_printf(&L->entry, "  %%v%u = getelementptr i8, ptr %s, i64 0\n", v, mem); return; }
        LBuf b = { 0 };
        lb_put(&b, "<");
        for (u32 k = 0; k < NL; k++) lb_printf(&b, "%si64 %llu", k ? ", " : "", (unsigned long long)(es * k));
        lb_put(&b, ">");
        lb_printf(&L->entry, "  %%v%u = getelementptr i8, ptr %s, <%u x i64> %s\n", v, mem, NL, b.p);
        free(b.p);
    } return;
    case IR_GLOBAL_ADDR: {
        NGen *G = L->G;
        u32 g = in->imm;
        if (!G->global_off[g]) {
            u64 size = type_size(L->c, L->m->globals[g].type);
            G->global_off[g] = G->globals_size + 1;
            G->globals_size += (u32)((size + 15) & ~15ull);
        }
        if (L->jit) {   // the interpreter's module variables, through the kernel's table
            G->global_used[g] = 1;
            const char *tab = E(L, "load ptr, ptr @__lane_gtab, align 8");
            R = E(L, "load ptr, ptr %s, align 8", E(L, "getelementptr ptr, ptr %s, i64 %u", tab, g));
        } else {
            R = E(L, "getelementptr i8, ptr @__lane_globals, i64 %u", G->global_off[g] - 1);
        }
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_DATA_ADDR:
        R = E(L, "getelementptr i8, ptr %s, i64 %u", ll_data_base(L), in->imm);
        if (V) R = ll_bcast(L, R, in->type);
        break;
    case IR_SHARED_ADDR:
        R = E(L, "load ptr, ptr %s, align 8", ll_ctx_field(L, CTX_OFF(shared)));
        R = ll_gep(L, R, in->imm);
        if (V) R = ll_bcast(L, R, in->type);
        break;
    case IR_BOUNDS: {
        // A linear index (ll_lane0) below the length in lane 0 + 7 is in bounds in every lane: one compare.
        const char *done = NULL, *x = lvy(L, in->a) && !lvy(L, in->b) ? ll_lane0(L, in->a, 0) : NULL;
        if (x) {
            const char *x64, *ok = ll_lane0_nowrap(L, in->a, x, &x64);
            const char *in_range = E(L, "icmp ult i64 %s, %s", E(L, "add i64 %s, %u", x64, NL - 1), lval(L, in->b, false));
            const char *check = ll_label(L);
            done = ll_label(L);
            EV(L, "br i1 %s, label %%%s, label %%%s, !prof !6", E(L, "and i1 %s, %s", ok, in_range), done, check);
            ll_place(L, check);
        }
        ll_bounds(L, in);
        if (done) {
            EV(L, "br label %%%s", done);
            ll_place(L, done);
        }
    } return;
    case IR_MATH:
        R = ll_math(L, in, V);
        break;
    case IR_ANY: case IR_ALL: case IR_NONE: case IR_BALLOT: {
        const char *A = lval_w(L, in->a), *M = ll_mask_w(L, in->c);
        const char *on = !strcmp(M, "splat (i32 -1)") ? A : E(L, "and <8 x i32> %s, %s", A, M);
        const char *bits = ll_bits_w(L, on);
        if (in->op == IR_BALLOT) R = int_resize(L, bits, (LSc){ LK_INT, 0, 32 }, lsc(L, in->type), false);
        else if (in->op == IR_ANY) R = E(L, "icmp ne i32 %s, 0", bits);
        else if (in->op == IR_NONE) R = E(L, "icmp eq i32 %s, 0", bits);
        else {
            const char *off = E(L, "xor <8 x i32> %s, splat (i32 -1)", M);
            R = E(L, "icmp eq i32 %s, 255", ll_bits_w(L, E(L, "or <8 x i32> %s, %s", A, off)));
        }
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_REDUCE: {
        TypeId t = in->type;
        LSc s = lsc(L, eelem(L, t));
        u32 n = ecount(L, t);
        const char *A = lval(L, in->a, true), *M = ll_mask(L, in->c);
        R = "zeroinitializer";
        for (u32 e = 0; e < n; e++) {
            const char *r = ll_reduce_vec(L, in->imm, s, eget(L, A, t, true, e), M);
            R = n > 1 ? eset(L, R, t, false, e, r) : r;
        }
        if (V) R = ll_bcast(L, R, t);
    } break;
    case IR_PREFIX_ADD: {
        TypeId t = in->type;
        LSc s = lsc(L, eelem(L, t));
        u32 n = ecount(L, t);
        const char *A = lval(L, in->a, true), *M = ll_mask(L, in->c);
        const char *st = sc_ty(L, s), *vtt = lvt(L, st);
        R = "zeroinitializer";
        for (u32 e = 0; e < n; e++) {
            const char *x = eget(L, A, t, true, e);
            const char *id = ls(L, "splat (%s %s)", st, ll_identity(L, RED_ADD, s));
            x = E(L, "select <%u x i1> %s, %s %s, %s %s", NL, M, vtt, x, vtt, id);
            const char *run = ll_identity(L, RED_ADD, s), *out = "poison";
            for (u32 k = 0; k < NL; k++) {
                out = E(L, "insertelement %s %s, %s %s, i64 %u", vtt, out, st, run, k);
                const char *xk = E(L, "extractelement %s %s, i64 %u", vtt, x, k);
                run = s.k == LK_FLOAT ? E(L, "fadd %s %s, %s", st, run, xk) : E(L, "add %s %s, %s", st, run, xk);
            }
            R = n > 1 ? eset(L, R, t, true, e, out) : out;
        }
    } break;
    case IR_BROADCAST_FIRST: {
        if (!lvy(L, in->a)) { R = lval(L, in->a, false); if (V) R = ll_bcast(L, R, in->type); break; }
        const char *lane = ll_first_lane(L, ll_mask(L, in->c));
        lane = E(L, "and i32 %s, %u", lane, NL - 1);   // none on: lane 0
        R = ll_lane_of(L, lval(L, in->a, true), in->type, lane);
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_EXTRACT_LANE: {
        LSc sb = lsc(L, lvtype(L, in->b));
        const char *lane = int_resize(L, lval(L, in->b, false), sb, (LSc){ LK_INT, 0, 32 }, false);
        lane = E(L, "and i32 %s, %u", lane, NL - 1);
        if (!lvy(L, in->a)) R = lval(L, in->a, false);
        else R = ll_lane_of(L, lval(L, in->a, true), in->type, lane);
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_SHUFFLE: case IR_ROTATE: {
        LSc sb = lsc(L, lvtype(L, in->b));
        const char *x = int_resize(L, lval(L, in->b, true), sb, (LSc){ LK_INT, 0, 32 }, true);
        if (in->op == IR_ROTATE) x = E(L, "add <%u x i32> %s, %s", NL, x, ll_lane_ids(L));
        x = E(L, "and <%u x i32> %s, splat (i32 %u)", NL, x, NL - 1);
        R = ll_permute(L, lval(L, in->a, true), in->type, x);
    } break;
    case IR_ACTIVE_COUNT: case IR_FIRST_ACTIVE: {
        const char *M = ll_mask(L, in->c);
        if (in->op == IR_FIRST_ACTIVE) R = ll_first_lane(L, M);
        else {
            const char *b = E(L, "zext i8 %s to i32", ll_mask_bits(L, M));
            ll_declare(L, "@llvm.ctpop.i32", "declare i32 @llvm.ctpop.i32(i32)");
            R = E(L, "call i32 @llvm.ctpop.i32(i32 %s)", b);
        }
        R = int_resize(L, R, (LSc){ LK_INT, 0, 32 }, lsc(L, in->type), false);
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_CALL: {
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        IrFunc *g = L->m->fns[in->imm];
        R = ll_call(L, in->imm, items, n, in->c);
        if (!R) return;
        bool rv = g->kind != FK_FN && g->ret_varying;
        if (ll_ret_mem(L, g)) {
            if (V) R = ll_bcast(L, mem_load(L, R, in->type), in->type);
            else rmem = true;
        } else if (V && !rv) R = ll_bcast(L, R, in->type);
        else if (V && ll_wide(L, v)) rw = true;   // (the callee returns a wide mask)
    } break;
    case IR_CALL_EXTERN: {
        Symbol *s = L->c->syms[in->imm];
        ll_record_extern(L, in->imm);
        if (s->link.len) native_add_lib(s->link);
        const char *fn = ll_extern_decl(L, s, in);
        R = ll_call_c(L, fn, in);
        if (!R) return;
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_FN_ADDR:
        // A function value is LaneFn code (as the x86 backend's): the runtime calls it for
        // cpu.spawn and C callbacks. A thunk takes the arguments in slot layout.
        ll_queue(L, in->imm);
        L->thunk[in->imm] = 1;
        R = ls(L, "@\"lane_fn#%u\"", in->imm);
        if (V) R = ll_bcast(L, R, in->type);
        break;
    case IR_EXTERN_ADDR: {
        Symbol *s = L->c->syms[in->imm];
        ll_record_extern(L, in->imm);
        if (s->link.len) native_add_lib(s->link);
        R = ls(L, "@%.*s", (int)s->name.len, s->name.ptr);
        ll_declare(L, R, ls(L, "declare void %s()", R));
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_CALL_C: {
        R = ll_call_c(L, lval(L, in->a, false), in);
        if (!R) return;
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_CALL_PTR: {
        // A Lane fn through a function value (LaneFn): arguments and result in slot layout.
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        u32 size = 0;
        for (u32 i = 0; i < n; i++) size += ll_arg_size(L, lvtype(L, items[i]));
        const char *args = ll_entry_alloca(L, size + 8, 16);
        u32 off = 0;
        for (u32 i = 0; i < n; i++) {
            if (lvy(L, items[i])) { ll_fail(L, in->node, "a varying argument through a function value"); return; }
            TypeId at = lvtype(L, items[i]);
            if (ll_big(L, at)) EV(L, "store ptr %s, ptr %s, align 4", lval_mem(L, items[i]), ll_gep(L, args, off));
            else ll_slot_store(L, ll_gep(L, args, off), lval(L, items[i], false), at);
            off += ll_arg_size(L, at);
        }
        bool has_ret = in->type && in->type != L->t->t_void;
        bool rbig = has_ret && ll_big(L, in->type);
        const char *ret = rbig ? ll_mem_new(L, in->type) : has_ret ? ll_entry_alloca(L, ll_slot_size(L, in->type) + 8, 16) : "null";
        EV(L, "call void %s(ptr %s, ptr %s, ptr %%ctx, ptr null)", lval(L, in->a, false), args, ret);
        ll_check_failed(L);
        if (!has_ret) return;
        if (rbig && !V) { R = ret; rmem = true; break; }
        R = rbig ? mem_load(L, ret, in->type) : ll_slot_load(L, ret, in->type);
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_DISPATCH: {
        IrFunc *k = L->m->fns[in->imm];
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        if (V) { ll_fail(L, in->node, "cpu.dispatch from SPMD code"); return; }
        if (ir_traces(L->m, in->imm)) {
            Unit *u = &L->c->modules[f->module]->units[f->unit];
            u32 tok = u->ast.token[in->node];
            diag_emit(L->c->diags, DIAG_ERROR, 706, u->file, u->toks.offset[tok], u->toks.length[tok], RAYS_ON_CPU, (int)k->name.len, k->name.ptr);
            L->failed = true;
            return;
        }
        ll_queue(L, in->imm);
        L->wrapped[in->imm] = 1;
        // The arguments in memory layout, each 16-byte aligned (the wrapper reads them back).
        u64 off = 0;
        u64 offs[64];
        for (u32 i = 0; i + 1 < n && i < k->param_count && i < 64; i++) {
            offs[i] = off;
            off += (type_size(L->c, k->param_types[i]) + 15) & ~15ull;
        }
        const char *args = ll_entry_alloca(L, off + 16, 16);
        for (u32 i = 0; i + 1 < n && i < k->param_count && i < 64; i++) {
            if (lvy(L, items[i + 1])) { ll_fail(L, in->node, "a varying dispatch argument"); return; }
            if (ll_mem(L, items[i + 1])) ll_memcpy(L, ll_gep(L, args, offs[i]), lval_mem(L, items[i + 1]), type_size(L->c, k->param_types[i]));
            else mem_store(L, ll_gep(L, args, offs[i]), lval(L, items[i + 1], false), k->param_types[i]);
        }
        const char *d = ll_entry_alloca(L, sizeof(LaneDispatch), 16);
        EV(L, "store ptr @\"lane_kernel#%u\", ptr %s, align 8", in->imm, ll_gep(L, d, offsetof(LaneDispatch, fn)));
        EV(L, "store ptr %s, ptr %s, align 8", args, ll_gep(L, d, offsetof(LaneDispatch, args)));
        TypeId ct = lvtype(L, items[0]);
        u32 dims = ecount(L, ct);
        const char *cnt = lval(L, items[0], false);
        for (u32 dd = 0; dd < 3; dd++) {
            const char *c = dd < dims ? (dims > 1 ? E(L, "extractvalue %s %s, %u", ll_ty(L, ct, false), cnt, dd) : cnt) : "1";
            EV(L, "store i32 %s, ptr %s, align 4", c, ll_gep(L, d, offsetof(LaneDispatch, count) + 4 * dd));
            EV(L, "store i32 %u, ptr %s, align 4", k->group[dd] ? k->group[dd] : 1, ll_gep(L, d, offsetof(LaneDispatch, group) + 4 * dd));
        }
        EV(L, "store i32 %llu, ptr %s, align 4", (unsigned long long)k->shared_size, ll_gep(L, d, offsetof(LaneDispatch, shared_size)));
        EV(L, "store i32 %u, ptr %s, align 4", kernel_uses_barrier(k) ? 1 : 0, ll_gep(L, d, offsetof(LaneDispatch, barrier)));
        const char *pool = "null";
        if (in->a) pool = E(L, "load ptr, ptr %s, align 8", lval(L, in->a, false));   // a cpu.Pool: its handle first
        EV(L, "store ptr %s, ptr %s, align 8", pool, ll_gep(L, d, offsetof(LaneDispatch, pool)));
        ll_declare(L, "@lane_dispatch", "declare void @lane_dispatch(ptr, ptr)");
        EV(L, "call void @lane_dispatch(ptr %%ctx, ptr %s)", d);
        ll_check_failed(L);
    } return;
    case IR_GPU_SPIRV: {
        // The kernel's SPIR-V words, once in the program's constant data (as the x86 backend).
        IrFunc *k = L->m->fns[in->imm];
        if (!k->spv_data_at) {
            u32 errors = L->c->diags->error_count;
            if (!kernel_spirv(L->c, L->m, in->imm, module_gpu_lanes(L->c, f->module))) {
                if (L->c->diags->error_count == errors) ll_fail(L, in->node, "this kernel as SPIR-V");
                L->failed = true;
                return;
            }
            u64 at = data_reserve(L->m, (u64)k->spv_count * 4, 4);
            memcpy(L->m->data + at, k->spv_words, (size_t)k->spv_count * 4);
            k->spv_data_at = (u32)at + 1;
        }
        const char *p = E(L, "getelementptr i8, ptr %s, i64 %u", ll_data_base(L), k->spv_data_at - 1);
        R = E(L, "insertvalue { ptr, i64 } zeroinitializer, ptr %s, 0", p);
        R = E(L, "insertvalue { ptr, i64 } %s, i64 %u, 1", R, k->spv_count);
        if (V) R = ll_bcast(L, R, in->type);
    } break;
    case IR_INTRINSIC: {
        u16 b = (u16)in->imm;
        bool sampled = b == B_SAMPLE_LOD || b == B_SAMPLE_CMP_LOD || b == B_GATHER4 || b == B_GATHER4_CMP;
        if (!L->jit || (b != B_LOAD && b != B_STORE && !sampled)) {
            // As the x86 backend: textures run under lane test only; the GPU host API skips the output.
            if (!L->jit && !strncmp(builtin_info[b].name, "gpu.", 4)) {
                if (!L->G->gpu_host) {
                    Unit *u = &L->c->modules[f->module]->units[f->unit];
                    u32 tok = u->ast.token[in->node];
                    diag_emit(L->c->diags, DIAG_WARNING, 705, u->file, u->toks.offset[tok], u->toks.length[tok],
                              "not built: %s is part of the std.gpu host API, which executables get with roadmap M3", builtin_info[b].name);
                }
                L->G->gpu_host = true;
                L->failed = true;
                return;
            }
            ll_fail(L, in->node, "%s%s", builtin_info[b].name, L->jit ? "" : " in executables");
            return;
        }
        // Lane by lane (once when nothing varies), through the compiler's texture helpers:
        // coordinates at S (i64 each, or f32 when sampled), the texel at S + 32 in memory layout,
        // a compare reference or component at S + 12 and the builtin at S + 16.
        u32 *args = ir_list_items(f, in->list);
        IrValue coord = sampled ? args[2] : args[1];
        TypeId ct = lvtype(L, coord), tt = b == B_STORE ? lvtype(L, args[2]) : in->type;
        LLeaves *cl = ll_leaves(L, ct);
        if (cl->state != 1 || cl->n > 3) { ll_fail(L, in->node, "these texture coordinates"); return; }
        bool any_vary = false;
        for (u32 j = 0; j < ir_list_count(f, in->list); j++) any_vary |= lvy(L, args[j]);
        if (in->c && lvy(L, in->c)) any_vary = true;
        u32 lanes = b == B_STORE ? (any_vary ? NL : 1) : (V ? NL : 1);
        const char *S = ll_entry_alloca(L, 64, 16);
        const char *texel = ll_gep(L, S, 32);
        const char *fn = b == B_LOAD ? "@nh_tex_load" : b == B_STORE ? "@nh_tex_store" : b == B_SAMPLE_LOD ? "@nh_tex_sample" : "@nh_tex_sample_ext";
        ll_declare(L, fn, ls(L, "declare void %s(i32, %s)", fn, sampled ? "i32, ptr, ptr" : "ptr, ptr"));
        const char *M = b == B_STORE && in->c ? ll_mask(L, in->c) : NULL;
        R = V ? "zeroinitializer" : NULL;
        for (u32 k = 0; k < lanes; k++) {
            const char *done = NULL, *from = NULL;
            if (M) {
                const char *yes = ll_label(L);
                done = ll_label(L);
                from = L->end_label[L->block];
                EV(L, "br i1 %s, label %%%s, label %%%s", E(L, "extractelement <%u x i1> %s, i32 %u", NL, M, k), yes, done);
                ll_place(L, yes);
            }
            const char *lane = ls(L, "%u", k);
            #define LANE_OF(x) (lvy(L, x) ? ll_lane_of(L, lval(L, x, true), lvtype(L, x), lane) : lval(L, x, false))
            ll_memzero(L, S, 64);
            const char *c = LANE_OF(coord);
            bool cs = ll_scalar(L, ct);
            for (u32 d = 0; d < cl->n; d++) {
                LSc sc = lsc(L, cl->l[d].t);
                const char *x = cs ? c : E(L, "extractvalue %s %s%s", ll_ty(L, ct, false), c, ll_path(L, &cl->l[d]));
                if (sampled) EV(L, "store float %s, ptr %s, align 4", x, ll_gep(L, S, 4 * d));
                else EV(L, "store i64 %s, ptr %s, align 8", int_resize(L, x, sc, (LSc){ LK_INT, sc.sg, 64 }, false), ll_gep(L, S, 8 * d));
            }
            if (b == B_STORE) mem_store(L, texel, LANE_OF(args[2]), tt);
            const char *tex = LANE_OF(args[0]);
            if (b == B_SAMPLE_CMP_LOD || b == B_GATHER4 || b == B_GATHER4_CMP) {
                TypeId rt3 = lvtype(L, args[3]);
                mem_store(L, ll_gep(L, S, 12), LANE_OF(args[3]), rt3);
                EV(L, "store i32 %u, ptr %s, align 4", b, ll_gep(L, S, 16));
            }
            if (sampled) EV(L, "call void %s(i32 %s, i32 %s, ptr %s, ptr %s)", fn, tex, LANE_OF(args[1]), S, texel);
            else EV(L, "call void %s(i32 %s, ptr %s, ptr %s)", fn, tex, S, texel);
            #undef LANE_OF
            if (b != B_STORE) {
                const char *x = mem_load(L, texel, tt);
                R = V ? ll_set_lane(L, R, tt, k, x) : x;
            }
            if (M) {
                EV(L, "br label %%%s", done);
                ll_place(L, done);
                (void)from;
            }
        }
        if (b == B_STORE) return;
    } break;
    case IR_EXPECT: {
        const char *A = lval(L, in->a, true);
        const char *bad = E(L, "and <%u x i1> %s, %s", NL, E(L, "xor <%u x i1> %s, splat (i1 true)", NL, A), ll_mask(L, in->c));
        const char *lane = ll_first_lane(L, bad);
        ll_fail_if(L, E(L, "icmp ult i32 %s, %u", lane, NL), LANE_FAIL_EXPECT, in->node, lane, NULL, NULL);
    } return;
    case IR_BARRIER:
        ll_declare(L, "@lane_gang_yield", "declare void @lane_gang_yield()");
        EV(L, "call void @lane_gang_yield()");
        return;
    case IR_ATOMIC: {
        // One read-modify-write per lane that is on, in lane order; each lane gets its old value
        // (seq_cst, as the interpreter's). CAS: items are the expected value, then the new one.
        u32 *items = ir_list_items(f, in->list);
        u32 n = ir_list_count(f, in->list);
        LSc s = lsc(L, in->type);
        const char *st = sc_ty(L, s);
        static const char *ops[] = { "add", "min", "max", "and", "or", "xor", "xchg" };
        const char *op = in->imm < ATOM_CAS ? ops[in->imm] : NULL;
        if (op && !s.sg && (in->imm == ATOM_MIN || in->imm == ATOM_MAX)) op = in->imm == ATOM_MIN ? "umin" : "umax";
        if (!V) {
            const char *p = lval(L, in->a, false), *x = lval(L, items[0], false);
            if (op) R = E(L, "atomicrmw %s ptr %s, %s %s seq_cst, align %u", op, p, st, x, mem_bytes(s));
            else {
                const char *y = n > 1 ? lval(L, items[1], false) : x;
                R = E(L, "extractvalue { %s, i1 } %s, 0", st, E(L, "cmpxchg ptr %s, %s %s, %s %s seq_cst seq_cst, align %u", p, st, x, st, y, mem_bytes(s)));
            }
            break;
        }
        const char *P = lval(L, in->a, true), *X = lval(L, items[0], true), *Y = n > 1 ? lval(L, items[1], true) : X;
        const char *M = ll_mask(L, in->c);
        R = "zeroinitializer";
        for (u32 k = 0; k < NL; k++) {
            const char *on = E(L, "extractelement <%u x i1> %s, i32 %u", NL, M, k);
            const char *yes = ll_label(L), *done = ll_label(L), *from = L->end_label[L->block];
            EV(L, "br i1 %s, label %%%s, label %%%s", on, yes, done);
            ll_place(L, yes);
            const char *p = E(L, "extractelement <%u x ptr> %s, i32 %u", NL, P, k);
            const char *x = E(L, "extractelement <%u x %s> %s, i32 %u", NL, st, X, k);
            const char *old;
            if (op) old = E(L, "atomicrmw %s ptr %s, %s %s seq_cst, align %u", op, p, st, x, mem_bytes(s));
            else {
                const char *y = E(L, "extractelement <%u x %s> %s, i32 %u", NL, st, Y, k);
                old = E(L, "extractvalue { %s, i1 } %s, 0", st, E(L, "cmpxchg ptr %s, %s %s, %s %s seq_cst seq_cst, align %u", p, st, x, st, y, mem_bytes(s)));
            }
            const char *yes_end = L->end_label[L->block];
            EV(L, "br label %%%s", done);
            ll_place(L, done);
            const char *r = E(L, "phi %s [ %s, %%%s ], [ 0, %%%s ]", st, old, yes_end, from);
            R = E(L, "insertelement <%u x %s> %s, %s %s, i32 %u", NL, st, R, st, r, k);
        }
    } break;
    case IR_JUMP: case IR_BRANCH: case IR_RETURN: case IR_UNREACHABLE: case IR_COUNT:
        return;   // terminators: ll_terminator
    }
    if (R && !rmem && ll_mem(L, v)) R = ll_to_mem(L, R, in->type);
    if (R && !rw && ll_wide(L, v)) R = ll_b2w(L, R);
    if (R) L->vname[v] = R;
}

// The operands a block's successors' phis take from it (broadcasts are made here).
static void ll_phi_edges(LL *L, u32 bi, u32 succ) {
    IrFunc *f = L->f;
    IrBlock *s = &f->blocks[succ];
    for (u32 k = 0; k < s->pred_count; k++) {
        if (s->preds[k] != bi) continue;
        for (u32 i = 0; i < s->phi_count; i++) {
            IrValue p = s->insts[i];
            IrValue x = ir_list_items(f, f->insts[p].list)[k];
            if (L->phi_tmp[p]) {   // a memory value: copied to the phi's transfer space (see ll_function)
                if (x) ll_memcpy(L, L->phi_tmp[p], lval_mem(L, x), type_size(L->c, f->insts[p].type));
                continue;
            }
            L->phi_in[p][k] = ll_wide(L, p) ? lval_w(L, x) : lval(L, x, lvy(L, p));
        }
    }
}

static void ll_terminator(LL *L, u32 bi, IrInst *in) {
    IrFunc *f = L->f;
    switch (in->op) {
    case IR_JUMP:
        ll_phi_edges(L, bi, in->imm);
        EV(L, "br label %%b%u", in->imm);
        return;
    case IR_BRANCH: {
        ll_phi_edges(L, bi, in->imm);
        if (in->imm2 != in->imm) ll_phi_edges(L, bi, in->imm2);
        const char *c = lval(L, in->a, false);
        EV(L, "br i1 %s, label %%b%u, label %%b%u", c, in->imm, in->imm2);
        return;
    }
    case IR_RETURN: {
        if (ll_ret_mem(L, f)) {
            if (in->a) ll_memcpy(L, "%sret", lval_mem(L, in->a), type_size(L->c, f->ret));
            else ll_memzero(L, "%sret", type_size(L->c, f->ret));
            EV(L, "ret void");
            return;
        }
        const char *rt = ll_ret_ty(L, f);
        if (!strcmp(rt, "void")) { EV(L, "ret void"); return; }
        bool rv = f->kind != FK_FN && f->ret_varying;
        EV(L, "ret %s %s", rt, !in->a ? "zeroinitializer" : ll_wide_ty(L, f->ret, rv) ? lval_w(L, in->a) : lval(L, in->a, rv));
        return;
    }
    case IR_UNREACHABLE:
        ll_fail_if(L, "true", LANE_FAIL_UNREACHABLE, in->node, "0", NULL, NULL);
        EV(L, "unreachable");
        return;
    default:
        EV(L, "unreachable");
        return;
    }
}

// Blocks in reverse post-order from the entry: every block after the blocks that dominate it,
// so each value is named before its uses. Unreachable blocks are left out.
static u32 ll_rpo(LL *L, u32 *order) {
    IrFunc *f = L->f;
    u32 n = f->block_count;
    u32 *stack = calloc(n + 1, sizeof(u32)), *next = calloc(n + 1, sizeof(u32));
    u32 *post = calloc(n + 1, sizeof(u32));
    u32 sp = 0, np = 0;
    memset(L->reach, 0, n);
    stack[sp++] = 0;
    L->reach[0] = 1;
    while (sp) {
        u32 b = stack[sp - 1];
        IrBlock *bl = &f->blocks[b];
        u32 succ[2], ns = 0;
        if (bl->count) {
            IrInst *t = &f->insts[bl->insts[bl->count - 1]];
            if (t->op == IR_JUMP) succ[ns++] = t->imm;
            if (t->op == IR_BRANCH) { succ[ns++] = t->imm; succ[ns++] = t->imm2; }
        }
        if (next[b] < ns) {
            u32 s = succ[next[b]++];
            if (!L->reach[s]) { L->reach[s] = 1; stack[sp++] = s; }
        } else {
            post[np++] = b;
            sp--;
        }
    }
    for (u32 i = 0; i < np; i++) order[i] = post[np - 1 - i];
    free(stack);
    free(next);
    free(post);
    return np;
}

// Whether a type holds an f64.
static bool ll_has_f64(LL *L, TypeId id, u32 depth) {
    if (!id || depth > 8) return false;
    const Type *ty = type_get(L->t, id);
    switch ((TypeKind)ty->kind) {
    case TY_FLOAT: return ty->bits == 64;
    case TY_VECTOR: case TY_MATRIX: case TY_ARRAY: return ll_has_f64(L, ty->elem, depth + 1);
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(L->t, id); i++) if (ll_has_f64(L, type_tuple_elem(L->t, id, i), depth + 1)) return true;
        return false;
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = L->c->syms[ty->decl];
        for (u32 i = 0; i < s->field_count; i++) if (ll_has_f64(L, s->fields[i].type, depth + 1)) return true;
        return false;
    }
    default: return false;
    }
}

// Whether a function computes with f64 (so it is strict: ll_strict).
static bool ll_computes_f64(LL *L, IrFunc *f) {
    for (u32 v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        switch ((IrOp)in->op) {
        case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_EQ: case IR_NE: case IR_LT: case IR_LE:
        case IR_GT: case IR_GE: case IR_CONVERT: case IR_MATH: case IR_REDUCE: case IR_PREFIX_ADD: case IR_MATMUL: case IR_NEG:
            if (ll_has_f64(L, in->type, 0) || (in->a && ll_has_f64(L, f->insts[in->a].type, 0))) return true;
            break;
        default: break;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Debug info: CodeView through LLVM's metadata (lld-link makes the PDB from it).
// Each Lane function is a DISubprogram named as the x86 backend names it
// (module.function), and every instruction has its source line and column:
// debuggers break on lines and show call stacks, and the runtime's crash
// report names Lane functions and lines. (!1 to !5: the compile unit and flags; !0 and !6
// are branch weights; the rest from !10.)

static void ll_md_string(LBuf *b, const char *s, i64 n) {
    lb_put(b, "\"");
    for (i64 i = 0; i < n && s[i]; i++) {
        u8 ch = (u8)s[i];
        if (ch == '\\' || ch == '"' || ch < 32 || ch >= 127) lb_printf(b, "\\%02X", ch);
        else { char t[2] = { (char)ch, 0 }; lb_put(b, t); }
    }
    lb_put(b, "\"");
}

static bool lb_write(LBuf *b, FILE *f);

static u32 ll_dbg_file(LL *L, Unit *u) {
    for (u32 i = 0; i < L->dbg_file_count; i++) if (L->dbg_paths[i] == u->path) return L->dbg_files[i];
    if (!(L->dbg_file_count & (L->dbg_file_count - 1)) || !L->dbg_file_count) {
        u32 cap = L->dbg_file_count ? L->dbg_file_count * 2 : 16;
        L->dbg_paths = realloc(L->dbg_paths, sizeof(char *) * cap);
        L->dbg_files = realloc(L->dbg_files, sizeof(u32) * cap);
    }
    u32 id = L->md++;
    char full[1024];
    if (!GetFullPathNameA(u->path, sizeof full, full, NULL)) snprintf(full, sizeof full, "%s", u->path);
    const char *slash = strrchr(full, '\\');
    lb_printf(&L->meta, "!%u = !DIFile(filename: ", id);
    ll_md_string(&L->meta, slash ? slash + 1 : full, (i64)strlen(slash ? slash + 1 : full));
    lb_put(&L->meta, ", directory: ");
    ll_md_string(&L->meta, full, slash ? (i64)(slash - full) : 0);
    lb_put(&L->meta, ")\n");
    L->dbg_paths[L->dbg_file_count] = u->path;
    L->dbg_files[L->dbg_file_count++] = id;
    return id;
}

static u32 ll_dbg_line(LL *L, IrFunc *f, u32 node, u32 *col) {
    Unit *u = &L->c->modules[f->module]->units[f->unit];
    unit_line_starts(L->arena, u);
    u32 line = 0, c = 0;
    if (node) unit_line_col(u, u->toks.offset[u->ast.token[node]], &line, &c);
    if (col) *col = c;
    return line;
}

// The function's DISubprogram, made the current scope (0 without debug info).
static void ll_dbg_function(LL *L, IrFunc *f) {
    L->dbg_sp = L->dbg_node = L->dbg_loc = 0;
    if (!L->dbg) return;
    Unit *u = &L->c->modules[f->module]->units[f->unit];
    u32 file = ll_dbg_file(L, u);
    u32 node = f->sym != UINT32_MAX ? L->c->syms[f->sym]->node : 0;
    if (!node) for (u32 v = 1; v < f->inst_count && !node; v++) node = f->insts[v].node;
    u32 line = ll_dbg_line(L, f, node, NULL);
    char name[512];
    cv_name(L->G, f, name, sizeof name);
    L->dbg_sp = L->md++;
    lb_printf(&L->meta, "!%u = distinct !DISubprogram(name: ", L->dbg_sp);
    ll_md_string(&L->meta, name, (i64)strlen(name));
    lb_printf(&L->meta, ", scope: !%u, file: !%u, line: %u, type: !4, scopeLine: %u, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !1)\n",
              file, file, line, line);
}

static u32 ll_dbg_loc(LL *L) {
    u32 node = L->cur_node;
    if (L->dbg_loc && node == L->dbg_node) return L->dbg_loc;
    u32 col = 0, line = node ? ll_dbg_line(L, L->f, node, &col) : 0;
    if (!line) {   // (code from no node: the function's own line)
        if (L->dbg_loc) return L->dbg_loc;
        line = ll_dbg_line(L, L->f, L->f->sym != UINT32_MAX ? L->c->syms[L->f->sym]->node : 0, &col);
    }
    L->dbg_node = node;
    L->dbg_loc = L->md++;
    lb_printf(&L->meta, "!%u = !DILocation(line: %u, column: %u, scope: !%u)\n", L->dbg_loc, line, col, L->dbg_sp);
    return L->dbg_loc;
}

// The module's debug metadata: the compile unit, its flags and what the functions made.
static void ll_dbg_header(LL *L, u32 main_fi, LBuf *out) {
    if (!L->dbg) return;
    IrFunc *f = L->m->fns[main_fi];
    u32 file = ll_dbg_file(L, &L->c->modules[f->module]->units[f->unit]);
    LBuf h = { 0 };
    lb_put(&h, "!llvm.dbg.cu = !{!1}\n!llvm.module.flags = !{!2, !3}\n");
    lb_printf(&h, "!1 = distinct !DICompileUnit(language: DW_LANG_C99, file: !%u, producer: \"lane\", isOptimized: true, "
                  "runtimeVersion: 0, emissionKind: LineTablesOnly)\n", file);
    lb_put(&h, "!2 = !{i32 2, !\"CodeView\", i32 1}\n!3 = !{i32 2, !\"Debug Info Version\", i32 3}\n");
    lb_put(&h, "!4 = !DISubroutineType(types: !5)\n!5 = !{}\n");
    *out = h;
}

static bool ll_dense(LL *L, IrInst *in, TypeId type);

// Element addresses (IR_ELEM_ADDR) that only dense accesses use, through a linear index with a
// uniform base: their accesses take lane 0's address (ll_dense_base), so the vector of 8
// addresses is made only on the slow path, where it is needed.
static void ll_lazy_ea(LL *L) {
    IrFunc *f = L->f;
    L->lazy_ea = arena_array(L->arena, u8, f->inst_count + 1);
    for (u32 v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        if (in->op == IR_ELEM_ADDR && lvy(L, v) && !lvy(L, in->a) && ll_linear(L, in->b, 0)) L->lazy_ea[v] = 1;
    }
    for (u32 v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        const char *fmt = ir_op_formats[in->op];
        if (!fmt) continue;
        bool dense_a = (in->op == IR_LOAD && lvy(L, v) && ll_dense(L, in, in->type)) ||
                       (in->op == IR_STORE && lvy(L, in->a) && ll_dense(L, in, lvtype(L, in->b)));
        for (const char *q = fmt; *q; q++) {
            if (*q == 'a' && in->a < f->inst_count && !dense_a) L->lazy_ea[in->a] = 0;
            if (*q == 'b' && in->b < f->inst_count) L->lazy_ea[in->b] = 0;
            if (*q == 'c' && in->c < f->inst_count) L->lazy_ea[in->c] = 0;
            if (*q == 'l' && in->list) {
                u32 *items = ir_list_items(f, in->list);
                for (u32 k = 0; k < ir_list_count(f, in->list); k++) if (items[k] < f->inst_count) L->lazy_ea[items[k]] = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Versioning on an all-on mask. A stretch of a block whose contiguous accesses (two or more)
// are under one mask is made twice: for when every lane of the mask is on (one test, movmsk),
// with the mask known all-on (ll_mask gives a constant, so the accesses are plain vector moves
// and LLVM drops what the mask guarded), and for the rest. Values the stretch makes are joined
// by phis. ISPC gets the same from foreach's full gangs; here it covers any mask: most gangs
// of a kernel guarded by `if (i < len(out))` take the first copy.

static bool ll_is_term(IrInst *in) {
    return in->op == IR_JUMP || in->op == IR_BRANCH || in->op == IR_RETURN || in->op == IR_UNREACHABLE;
}

// The mask to version the rest of block b on, from instruction i: 0 when it does not pay.
static IrValue ll_version_mask(LL *L, IrBlock *b, u32 i) {
    IrFunc *f = L->f;
    if (f->kind == FK_FN || getenv("LANE_LLVM_NO_VERSION")) return 0;
    IrInst *in = &f->insts[b->insts[i]];
    IrValue m = in->c;
    bool access = (in->op == IR_LOAD && lvy(L, b->insts[i]) && ll_dense(L, in, in->type)) ||
                  (in->op == IR_STORE && lvy(L, in->a) && ll_dense(L, in, lvtype(L, in->b)));
    if (!access || !m || !lvy(L, m) || f->insts[m].op == IR_ENTRY_MASK) return 0;
    u32 n = 0, len = 0;
    for (u32 k = i; k < b->count; k++, len++) {
        IrInst *x = &f->insts[b->insts[k]];
        if (ll_is_term(x)) break;
        if (x->op == IR_ALLOCA || x->op == IR_BARRIER) return 0;   // (an alloca's name is made once; barriers yield)
        if ((x->op == IR_LOAD || x->op == IR_STORE) && x->c == m) n++;
    }
    return n >= 2 && len <= 600 ? m : 0;
}

// Emits instructions i.. of block b (up to its terminator) twice, on mask m; returns the
// terminator's index.
static u32 ll_version(LL *L, IrBlock *b, u32 i, IrValue m) {
    IrFunc *f = L->f;
    u32 end = i;
    while (end < b->count && !ll_is_term(&f->insts[b->insts[end]])) end++;
    const char *all = E(L, "icmp eq i32 %s, 255", ll_bits_w(L, lval_w(L, m)));
    const char *yes = ll_label(L), *no = ll_label(L), *done = ll_label(L);
    EV(L, "br i1 %s, label %%%s, label %%%s, !prof !6", all, yes, no);
    const char **full = arena_array(L->arena, const char *, end - i + 1);
    // The all-on copy.
    ll_place(L, yes);
    L->epoch++;
    L->allon = m;
    for (u32 k = i; k < end && !L->failed; k++) ll_inst(L, b->insts[k]);
    L->allon = 0;
    for (u32 k = i; k < end; k++) { full[k - i] = L->vname[b->insts[k]]; L->vname[b->insts[k]] = NULL; }
    const char *yes_end = L->end_label[L->block];
    EV(L, "br label %%%s", done);
    // The masked copy.
    ll_place(L, no);
    L->epoch++;
    for (u32 k = i; k < end && !L->failed; k++) ll_inst(L, b->insts[k]);
    const char *no_end = L->end_label[L->block];
    EV(L, "br label %%%s", done);
    ll_place(L, done);
    L->epoch++;
    for (u32 k = i; k < end; k++) {
        IrValue v = b->insts[k];
        const char *a = full[k - i], *c = L->vname[v];
        if (!a || !c || !strcmp(a, c)) continue;
        const char *ty = ll_mem(L, v) ? "ptr" : ll_vty(L, f->insts[v].type, lvy(L, v));
        L->vname[v] = E(L, "phi %s [ %s, %%%s ], [ %s, %%%s ]", ty, a, yes_end, c, no_end);
    }
    return end;
}

static void ll_function(LL *L, u32 fi) {
    IrFunc *f = L->m->fns[fi];
    L->f = f;
    L->fi = fi;
    L->G->f = f;
    L->G->fi = fi;
    if (!f->built || f->broken) { ll_fail(L, 0, "function '%.*s' has no IR", (int)f->name.len, f->name.ptr); return; }
    if (f->kind == FK_VERTEX || f->kind == FK_FRAGMENT) { ll_fail(L, 0, "vertex and fragment stages"); return; }
    SavedCtx saved = ctx_enter(L->c, f->module, f->unit);
    L->tmp = 0;
    L->need_fret = false;
    L->strict = getenv("LANE_LLVM_LOOSE_F64") == NULL && ll_computes_f64(L, f);
    L->csr = 0;
    ll_dbg_function(L, f);
    L->entry.n = 0;
    if (L->entry.p) L->entry.p[0] = 0;
    L->blocks = calloc(f->block_count + 1, sizeof(LBuf));
    L->end_label = arena_array(L->arena, const char *, f->block_count + 1);
    L->bc = arena_array(L->arena, const char *, f->inst_count + 1);
    L->bc_block = arena_array(L->arena, u32, f->inst_count + 1);
    L->vname = arena_array(L->arena, const char *, f->inst_count + 1);
    L->phi_in = arena_array(L->arena, const char **, f->inst_count + 1);
    L->phi_tmp = arena_array(L->arena, const char *, f->inst_count + 1);
    ll_lazy_ea(L);
    L->reach = arena_array(L->arena, u8, f->block_count + 1);
    u32 *order = arena_array(L->arena, u32, f->block_count + 1);
    u32 norder = ll_rpo(L, order);
    for (u32 bi = 0; bi < f->block_count; bi++) {
        IrBlock *b = &f->blocks[bi];
        for (u32 i = 0; i < b->phi_count; i++) {
            IrValue p = b->insts[i];
            L->vname[p] = ls(L, "%%v%u", p);
            L->phi_in[p] = arena_array(L->arena, const char *, b->pred_count + 1);
            if (ll_mem(L, p)) {
                // A phi of a memory value: each predecessor copies its operand to the transfer
                // space, the block copies it to the phi's own (so phis that swap values work).
                L->phi_tmp[p] = ll_mem_new(L, f->insts[p].type);
                ll_declare(L, "@llvm.memcpy.p0.p0.i64", "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)");
                L->vname[p] = ll_mem_new(L, f->insts[p].type);
            }
        }
    }
    for (u32 oi = 0; oi < norder && !L->failed; oi++) {
        u32 bi = order[oi];
        IrBlock *b = &f->blocks[bi];
        L->block = bi;
        L->out = &L->blocks[bi];
        L->csr = 0;
        L->end_label[bi] = ls(L, "b%u", bi);
        bool terminated = false;
        L->epoch++;
        bool versioned = false;
        for (u32 i = b->phi_count; i < b->count && !L->failed; i++) {
            IrInst *in = &f->insts[b->insts[i]];
            if (in->op == IR_JUMP || in->op == IR_BRANCH || in->op == IR_RETURN || in->op == IR_UNREACHABLE) {
                L->cur_node = in->node;
                ll_terminator(L, bi, in);
                terminated = true;
                break;
            }
            IrValue m;
            if (!versioned && (m = ll_version_mask(L, b, i)) != 0) {
                i = ll_version(L, b, i, m) - 1;   // (on to the terminator)
                versioned = true;
                continue;
            }
            ll_inst(L, b->insts[i]);
        }
        if (!terminated) EV(L, "unreachable");
    }
    // Assemble: the signature, the entry block's allocas, then each block with its phis.
    LBuf *o = &L->code;
    if (!L->failed) {
        // (The program's main stays out of line: lane_main has no debug info, and a crash report ends at main.)
        lb_printf(o, "define internal fastcc %s %s(%s)%s #%u", ll_ret_ty(L, f), L->fname[fi], ll_sig_params(L, f),
                  fi == L->G->entry_fi ? " noinline" : "", L->strict ? 1 : 0);
        if (L->dbg_sp) lb_printf(o, " !dbg !%u", L->dbg_sp);
        lb_put(o, " {\n");
        lb_put(o, "entry:\n");
        if (L->entry.n) lb_put(o, L->entry.p);
        lb_put(o, "  br label %b0\n");
        for (u32 oi = 0; oi < norder; oi++) {
            u32 bi = order[oi];
            IrBlock *b = &f->blocks[bi];
            lb_printf(o, "b%u:\n", bi);
            for (u32 i = 0; i < b->phi_count; i++) {
                IrValue p = b->insts[i];
                IrInst *in = &f->insts[p];
                if (L->phi_tmp[p]) continue;
                lb_printf(o, "  %%v%u = phi %s ", p, ll_vty(L, in->type, lvy(L, p)));
                bool first = true;
                for (u32 k = 0; k < b->pred_count; k++) {
                    u32 pb = b->preds[k];
                    if (!L->reach[pb]) continue;
                    const char *xv = L->phi_in[p][k] ? L->phi_in[p][k] : "zeroinitializer";
                    lb_printf(o, "%s[ %s, %%%s ]", first ? "" : ", ", xv, L->end_label[pb]);
                    first = false;
                }
                lb_put(o, "\n");
            }
            for (u32 i = 0; i < b->phi_count; i++) {
                IrValue p = b->insts[i];
                if (!L->phi_tmp[p]) continue;
                lb_printf(o, "  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %s, ptr align 1 %s, i64 %llu, i1 false)\n",
                          L->vname[p], L->phi_tmp[p], (unsigned long long)type_size(L->c, f->insts[p].type));
            }
            if (L->blocks[bi].n) lb_put(o, L->blocks[bi].p);
        }
        if (L->need_fret) lb_printf(o, "fret:\n  ret %s\n", ll_zero_ret(L));
        lb_put(o, "}\n\n");
    }
    for (u32 bi = 0; bi < f->block_count; bi++) free(L->blocks[bi].p);
    free(L->blocks);
    L->blocks = NULL;
    L->dbg_sp = 0;   // (wrappers and thunks have no debug info)
    ctx_leave(L->c, saved);
}

// A kernel's LaneFn wrapper: its arguments from the dispatch's block, then the
// workgroup's gangs (ctx->gang_end) and further workgroups (ctx->group_end), as
// lane_cpu.c's run_group and run_groups expect of a kernel.
static void ll_kernel_wrapper(LL *L, u32 fi) {
    IrFunc *k = L->m->fns[fi];
    L->strict = false;
    L->f = k;
    L->fi = fi;
    L->tmp = 0;
    LBuf body = { 0 };
    L->out = &body;
    L->block = 0;
    const char *labels[1] = { "entry" };
    L->end_label = labels;
    L->cur_node = 0;
    ll_dbg_function(L, k);   // (named as the kernel: the kernel's code is inlined here)
    u64 off = 0;
    LBuf args = { 0 };
    for (u32 i = 0; i < k->param_count; i++) {
        if (ll_param_mem(L, k, i)) {   // (the dispatch's argument block is not written while the kernel runs)
            lb_printf(&args, "ptr %s, ", ll_gep(L, "%args", off));
            off += (type_size(L->c, k->param_types[i]) + 15) & ~15ull;
            continue;
        }
        const char *x = mem_load(L, ll_gep(L, "%args", off), k->param_types[i]);
        if (k->param_varying[i]) x = ll_bcast(L, x, k->param_types[i]);
        if (ll_wide_ty(L, k->param_types[i], k->param_varying[i])) x = ll_b2w(L, x);
        lb_printf(&args, "%s %s, ", ll_vty(L, k->param_types[i], k->param_varying[i]), x);
        off += (type_size(L->c, k->param_types[i]) + 15) & ~15ull;
    }
    lb_put(&args, "ptr %ctx");
    u32 gsize = k->group[0] ? k->group[0] : 1;
    LBuf *o = &L->code;
    #define CF(field) ll_ctx_field(L, CTX_OFF(field))
    L->out = &body;
    const char *f_sub = CF(subgroup), *f_gend = CF(gang_end), *f_gid = CF(group_id), *f_grend = CF(group_end);
    const char *f_gbase = CF(group_base), *f_tl = CF(gang_local), *f_tm = CF(gang_mask), *f_failed = CF(failed);
    const char *f_local[3], *f_global[3], *f_gb[3];
    for (u32 d = 0; d < 3; d++) {
        f_local[d] = ll_ctx_field(L, CTX_OFF(local_id) + (i32)(4 * NL * d));
        f_global[d] = ll_ctx_field(L, CTX_OFF(global_id) + (i32)(4 * NL * d));
        f_gb[d] = ll_ctx_field(L, CTX_OFF(group_base) + (i32)(4 * d));
    }
    #undef CF
    lb_printf(o, "define internal void @\"lane_kernel#%u\"(ptr %%args, ptr %%ret, ptr %%ctx, ptr %%maskp) #0", fi);
    if (L->dbg_sp) lb_printf(o, " !dbg !%u", L->dbg_sp);
    lb_put(o, " {\n");
    const char *dl = L->dbg_sp ? ls(L, ", !dbg !%u", ll_dbg_loc(L)) : "";
    lb_put(o, "entry:\n");
    if (body.p) lb_put(o, body.p);
    lb_printf(o, "  %%mw0 = load <%u x i32>, ptr %%maskp, align 4\n", NL);
    lb_put(o, "  br label %gang\n");
    // (The runtime's lane masks are 0 or -1: wide masks, passed as they are.)
    lb_printf(o, "gang:\n  %%mask = phi <%u x i32> [ %%mw0, %%entry ], [ %%mw, %%setids ]\n", NL);
    lb_printf(o, "  call fastcc void %s(%s, <%u x i32> %%mask)%s\n", L->fname[fi], args.p, NL, dl);
    lb_printf(o, "  %%failed = load i32, ptr %s, align 4\n", f_failed);
    lb_put(o, "  %isfailed = icmp ne i32 %failed, 0\n  br i1 %isfailed, label %done, label %more\n");
    lb_printf(o, "more:\n  %%sg = load i32, ptr %s, align 4\n  %%sg1 = add i32 %%sg, 1\n", f_sub);
    lb_printf(o, "  %%ge = load i32, ptr %s, align 4\n", f_gend);
    lb_put(o, "  %moregang = icmp ult i32 %sg1, %ge\n  br i1 %moregang, label %next, label %groups\n");
    lb_printf(o, "next:\n  store i32 %%sg1, ptr %s, align 4\n  br label %%setids\n", f_sub);
    lb_printf(o, "groups:\n  %%gid = load i32, ptr %s, align 4\n  %%gid1 = add i32 %%gid, 1\n", f_gid);
    lb_printf(o, "  %%grend = load i32, ptr %s, align 4\n", f_grend);
    lb_put(o, "  %moregroup = icmp ult i32 %gid1, %grend\n  br i1 %moregroup, label %group, label %done\n");
    lb_printf(o, "group:\n  store i32 %%gid1, ptr %s, align 4\n", f_gid);
    lb_printf(o, "  %%gb = load i32, ptr %s, align 4\n  %%gb1 = add i32 %%gb, %u\n  store i32 %%gb1, ptr %s, align 4\n", f_gbase, gsize, f_gbase);
    lb_printf(o, "  store i32 0, ptr %s, align 4\n  br label %%setids\n", f_sub);
    lb_printf(o, "setids:\n  %%g = load i32, ptr %s, align 4\n  %%g64 = zext i32 %%g to i64\n", f_sub);
    lb_printf(o, "  %%tl = load ptr, ptr %s, align 8\n  %%tm = load ptr, ptr %s, align 8\n", f_tl, f_tm);
    for (u32 d = 0; d < 3; d++) {
        lb_printf(o, "  %%lp%u = getelementptr [3 x [%u x i32]], ptr %%tl, i64 %%g64, i64 %u\n", d, NL, d);
        lb_printf(o, "  %%l%u = load <%u x i32>, ptr %%lp%u, align 4\n", d, NL, d);
        lb_printf(o, "  store <%u x i32> %%l%u, ptr %s, align 4\n", NL, d, f_local[d]);
        lb_printf(o, "  %%b%u = load i32, ptr %s, align 4\n", d, f_gb[d]);
        lb_printf(o, "  %%bi%u = insertelement <%u x i32> poison, i32 %%b%u, i64 0\n", d, NL, d);
        lb_printf(o, "  %%bs%u = shufflevector <%u x i32> %%bi%u, <%u x i32> poison, <%u x i32> zeroinitializer\n", d, NL, d, NL, NL);
        lb_printf(o, "  %%gl%u = add <%u x i32> %%l%u, %%bs%u\n", d, NL, d, d);
        lb_printf(o, "  store <%u x i32> %%gl%u, ptr %s, align 4\n", NL, d, f_global[d]);
    }
    lb_printf(o, "  %%mp = getelementptr [%u x i32], ptr %%tm, i64 %%g64\n  %%mw = load <%u x i32>, ptr %%mp, align 4\n", NL, NL);
    lb_put(o, "  br label %gang\n");
    lb_put(o, "done:\n  ret void\n}\n\n");
    L->dbg_sp = 0;
    free(body.p);
    free(args.p);
}


// A function value's code: LaneFn, arguments and result in slot layout.
static void ll_fn_thunk(LL *L, u32 fi) {
    IrFunc *g = L->m->fns[fi];
    L->strict = false;
    L->f = g;
    L->fi = fi;
    L->tmp = 0;
    LBuf body = { 0 }, args = { 0 };
    L->out = &body;
    L->block = 0;
    const char *labels[1] = { "entry" };
    L->end_label = labels;
    L->cur_node = 0;
    ll_dbg_function(L, g);   // (named as the function: its code may be inlined here)
    if (g->kind != FK_FN) { ll_fail(L, 0, "an spmd fn as a value"); return; }
    u32 off = 0;
    const char *sret = NULL;
    if (ll_ret_mem(L, g)) {   // where the caller says, if it wants it
        const char *m = E(L, "alloca [%llu x i8], align 16", (unsigned long long)type_size(L->c, g->ret));
        sret = E(L, "select i1 %s, ptr %%ret, ptr %s", E(L, "icmp ne ptr %%ret, null"), m);
        lb_printf(&args, "ptr %s, ", sret);
    }
    for (u32 i = 0; i < g->param_count; i++) {
        const char *q = ll_gep(L, "%args", off);
        if (ll_param_mem(L, g, i)) {
            lb_printf(&args, "ptr %s, ", E(L, "load ptr, ptr %s, align 4", q));
        } else {
            const char *x = ll_slot_load(L, q, g->param_types[i]);
            lb_printf(&args, "%s %s, ", ll_ty(L, g->param_types[i], false), x);
        }
        off += ll_arg_size(L, g->param_types[i]);
    }
    lb_put(&args, "ptr %ctx");
    const char *rt = ll_ret_ty(L, g);
    if (sret) {
        EV(L, "call fastcc void %s(%s)", L->fname[fi], args.p);
    } else if (!strcmp(rt, "void")) EV(L, "call fastcc void %s(%s)", L->fname[fi], args.p);
    else {
        const char *r = E(L, "call fastcc %s %s(%s)", rt, L->fname[fi], args.p);
        const char *has = E(L, "icmp ne ptr %%ret, null");
        EV(L, "br i1 %s, label %%store, label %%done", has);
        lb_put(&body, "store:\n");
        ll_slot_store(L, "%ret", r, g->ret);
        EV(L, "br label %%done");
        lb_put(&body, "done:\n");
    }
    EV(L, "ret void");
    lb_printf(&L->code, "define internal void @\"lane_fn#%u\"(ptr %%args, ptr %%ret, ptr %%ctx, ptr %%maskp) #0", fi);
    if (L->dbg_sp) lb_printf(&L->code, " !dbg !%u", L->dbg_sp);
    lb_printf(&L->code, " {\nentry:\n%s}\n\n", body.p);
    L->dbg_sp = 0;
    free(body.p);
    free(args.p);
}

// lane_main: the runtime's entry (lane_cpu.c's main) calls it with a LaneFn's arguments.
static void ll_main_wrapper(LL *L, u32 fi) {
    IrFunc *f = L->m->fns[fi];
    LBuf *o = &L->code;
    lb_put(o, "define void @lane_main(ptr %args, ptr %ret, ptr %ctx, ptr %maskp) #0 {\n");
    const char *rt = ll_ret_ty(L, f);
    if (!strcmp(rt, "void")) lb_printf(o, "  call fastcc void %s(ptr %%ctx)\n", L->fname[fi]);
    else {
        lb_printf(o, "  %%r = call fastcc %s %s(ptr %%ctx)\n", rt, L->fname[fi]);
        LSc s = lsc(L, f->ret);
        if (s.k == LK_INT && s.bits <= 32) {
            if (s.bits < 32) lb_printf(o, "  %%r32 = %s %s %%r to i32\n  store i32 %%r32, ptr %%ret, align 4\n", s.sg ? "sext" : "zext", rt);
            else lb_put(o, "  store i32 %r, ptr %ret, align 4\n");
        }
    }
    lb_put(o, "  ret void\n}\n\n");
}

static bool lb_write(LBuf *b, FILE *f) { return !b->n || fwrite(b->p, 1, b->n, f) == b->n; }

// Compiles main and everything it reaches through LLVM: obj_path gets the
// program's data (as the x86 backend writes it, without code) and code_obj the
// code clang makes from obj_path's .ll. Both are linked with the CPU runtime.
static bool llvm_compile(LL *L, Checker *c, const char *clang, LBuf *dbgh, const char *code_obj, char *link_args, u32 link_cap);

static void ll_free(LL *L) {
    free(L->head.p);
    free(L->code.p);
    free(L->entry.p);
    free(L->meta.p);
    free(L->dbg_paths);
    free(L->dbg_files);
    free(L);
}

// code_obj: where clang's object goes (or the base name of the partitions'); link_args:
// what to give the linker for the code (the objects and, for partitions, the LTO options).
static bool llvm_build_obj(Checker *c, IrModule *m, u32 main_fi, const u32 *exports, u32 nexports, const char *obj_path,
                           const char *code_obj, char *link_args, u32 link_cap, bool *skipped) {
    u64 t_start = time_now_ns();
    native_lib_count = 0;
    *skipped = false;
    NGen *G = arena_item(c->arena, NGen);
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->obj = true;
    G->entry_fi = main_fi;
    G->global_off = arena_array(c->arena, u32, m->global_count + 1);
    ng_sym(G, NSYM_DATA, NULL);
    ng_sym(G, NSYM_GLOBALS, NULL);
    ng_sym(G, NSYM_STRINGS, NULL);
    LL *L = calloc(1, sizeof *L);
    L->G = G;
    L->c = c;
    L->m = m;
    L->t = &c->types;
    L->arena = c->arena;
    L->queued = arena_array(c->arena, u8, m->fn_count + 1);
    L->fname = arena_array(c->arena, const char *, m->fn_count + 1);
    L->queue = arena_array(c->arena, u32, m->fn_count + 1);
    L->may_fail = arena_array(c->arena, u8, m->fn_count + 1);
    L->wrapped = arena_array(c->arena, u8, m->fn_count + 1);
    L->thunk = arena_array(c->arena, u8, m->fn_count + 1);
    L->dbg = true;
    L->md = 10;
    lb_put(&L->head, "target triple = \"x86_64-pc-windows-msvc\"\n\n");
    lb_put(&L->head, "@__lane_data = external global [0 x i8]\n@__lane_globals = external global [0 x i8]\n"
                     "@__lane_strings = external constant [0 x i8]\n");
    ll_declare(L, "@llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)");
    if (nexports) {
        // A library: each @export is its function value's code (LaneFn), as the x86
        // backend exports it, so hosts built by either backend call it the same way.
        for (u32 k = 0; k < nexports; k++) { ll_queue(L, exports[k]); L->thunk[exports[k]] = 1; }
    } else {
        ll_queue(L, main_fi);
    }
    for (u32 q = 0; q < L->queue_count && !L->failed; q++) ll_function(L, L->queue[q]);
    for (u32 q = 0; q < L->queue_count && !L->failed; q++) if (L->wrapped[L->queue[q]]) ll_kernel_wrapper(L, L->queue[q]);
    for (u32 q = 0; q < L->queue_count && !L->failed; q++) if (L->thunk[L->queue[q]]) ll_fn_thunk(L, L->queue[q]);
    if (!L->failed && !nexports) ll_main_wrapper(L, main_fi);
    for (u32 k = 0; k < nexports && !L->failed; k++) {
        Str nm = m->fns[exports[k]]->name;
        lb_printf(&L->code, "@lane_export_%.*s = alias void (ptr, ptr, ptr, ptr), ptr @\"lane_fn#%u\"\n", (int)nm.len, nm.ptr, exports[k]);
        // (The runtime's entry point names lane_main; a library never runs it.)
        if (k == 0) lb_printf(&L->code, "@lane_main = alias void (ptr, ptr, ptr, ptr), ptr @\"lane_fn#%u\"\n", exports[k]);
    }
    g_time_codegen += time_now_ns() - t_start;
    if (L->failed) {
        *skipped = G->gpu_host && c->diags->error_count == 0;
        ll_free(L);
        return false;
    }
    native_check_externs(G);
    if (G->failed) { *skipped = G->gpu_host && c->diags->error_count == 0; return false; }

    // The data object: .data (constant data, module variables) and .rdata (failure messages).
    u8 *data;
    u32 data_total, globals_base, ndrel;
    CoffReloc *drel;
    if (!native_data_section(G, main_fi, &data, &data_total, &globals_base, &drel, &ndrel)) return false;
    CoffSymbol *syms = arena_array(c->arena, CoffSymbol, G->sym_count + 1);
    for (u32 i = 0; i < G->sym_count; i++) {
        const char *n = G->syms[i].name;
        if (strcmp(n, NSYM_DATA) == 0) syms[i] = (CoffSymbol){ n, 0, 1, 1, 0 };
        else if (strcmp(n, NSYM_GLOBALS) == 0) syms[i] = (CoffSymbol){ n, globals_base, 1, 1, 0 };
        else if (strcmp(n, NSYM_STRINGS) == 0) syms[i] = (CoffSymbol){ n, 0, 2, 1, 0 };
        else syms[i] = (CoffSymbol){ n, 0, 0, 1, 0 };
    }
    const char nul = 0;
    CoffSection secs[2] = {
        { ".data", data, data_total ? data_total : 16, drel, ndrel, 0xC0500040u, 0, 0 },
        { ".rdata", G->strings_n ? (const u8 *)G->strings : (const u8 *)&nul, G->strings_n ? G->strings_n : 1, NULL, 0, 0x40500040u, 0, 0 },
    };
    bool ok = coff_write(obj_path, secs, 2, syms, G->sym_count);
    free(data);
    if (!ok) { diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "cannot write %s", obj_path); return false; }

    // The code: one module, or for a large program several compiled at once (llvm_compile).
    u64 t_obj = time_now_ns();
    char clang[MAX_PATH];
    if (!find_llvm_tool("clang.exe", clang, sizeof clang)) {
        char bin[MAX_PATH];
        if (find_llvm_bin(bin, sizeof bin))
            diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "the LLVM in %s has no clang.exe, which --release builds need: install all of LLVM, "
                      "or set LANE_LLVM to an installation that has clang", bin);
        else diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "%s", llvm_missing);
        ll_free(L);
        return false;
    }
    LBuf dbgh = { 0 };
    ll_dbg_header(L, nexports ? exports[0] : main_fi, &dbgh);
    bool built = llvm_compile(L, c, clang, &dbgh, code_obj, link_args, link_cap);
    free(dbgh.p);
    ll_free(L);
    g_time_obj += time_now_ns() - t_obj;
    return built;
}

// ---------------------------------------------------------------------------
// Compiling the module: clang, once or in partitions
//
// A program is one module: <code>.ll, compiled by clang to <code>, linked as is.
// LaneEngine's editor is 38 MB of IR and clang takes most of a minute on it, on
// one thread, at any optimization level; with LANE_LLVM_PARTS it is split into
// partitions of its functions, each compiled by its own clang at once, as ThinLTO
// bitcode: lld-link then optimizes across them (importing and inlining across
// partitions, on every core) and keeps each partition's result in <out>\lto, so a
// rebuild that changes a few functions recompiles only their partitions' code.
// That builds about 4x faster, for somewhat slower code.

typedef struct LChunk {
    u64 at, end;       // in L->code
    const char *name;  // the function (or alias) it defines
    u32 len;
    i32 target;        // an alias: the chunk of its function
    u32 part, stamp;
} LChunk;

static u64 ll_name_hash(const char *s, u32 n) {
    u64 h = 1469598103934665603ull;
    for (u32 i = 0; i < n; i++) h = (h ^ (u8)s[i]) * 1099511628211ull;
    return h;
}

// The name after '@' at p: quoted ("...") or bare; *n its length.
static const char *ll_at_name(const char *p, u32 *n) {
    if (*p == '"') {
        const char *e = strchr(p + 1, '"');
        *n = e ? (u32)(e - p - 1) : 0;
        return p + 1;
    }
    const char *e = p;
    while (*e && *e != '(' && *e != ' ' && *e != ',') e++;
    *n = (u32)(e - p);
    return p;
}

typedef struct LClang {
    char  cmd[4 * MAX_PATH + 512];
    char *out;
    u32   code;
} LClang;

static DWORD WINAPI ll_clang_thread(void *p) {
    LClang *job = p;
    job->code = run_capture(job->cmd, job->out, 65536);
    return 0;
}

// The metadata a text refers to (!N), with what those refer to, marked in `want`.
static void ll_md_refs(const char *s, u64 n, u8 *want, u32 count, u32 *stack, u32 *sp) {
    for (u64 i = 0; i + 1 < n; i++) {
        if (s[i] != '!' || s[i + 1] < '0' || s[i + 1] > '9') continue;
        u32 id = (u32)strtoul(s + i + 1, NULL, 10);
        if (id < count && !want[id]) { want[id] = 1; stack[(*sp)++] = id; }
    }
}

static bool llvm_compile(LL *L, Checker *c, const char *clang, LBuf *dbgh, const char *code_obj, char *link_args, u32 link_cap) {
    const char *extra = getenv("LANE_LLVM_FLAGS");
    // AVX2 (x86-64-v3, what lane_cpu.c checks for). LLVM scalarizes gathers on CPUs it does
    // not tune as fast-gather; LANE_LLVM_FLAGS="-Xclang -target-feature -Xclang +fast-gather"
    // asks for vpgatherdd (as the x86 backend emits), but clang 23 hangs on some programs then.
    u32 cores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    // One module by default: the best code (on LaneEngine's collision benchmark the
    // partitions' code was ~15% slower). LANE_LLVM_PARTS=auto: about a partition per MB of IR,
    // up to two per core (the link's ThinLTO backends run a partition per thread); =N: N.
    u32 parts = 1;
    const char *pe = getenv("LANE_LLVM_PARTS");
    if (pe && !strcmp(pe, "auto")) {
        parts = (u32)(L->code.n / (1u << 20));
        if (parts > 2 * cores) parts = 2 * cores;
    } else if (pe) {
        parts = (u32)strtoul(pe, NULL, 10);
    }
    if (parts > 64) parts = 64;
    const char *tail = LL_ATTRIBUTES "!0 = !{!\"branch_weights\", i32 1, i32 100000}\n!6 = !{!\"branch_weights\", i32 100000, i32 1}\n";

    if (parts <= 1) {
        char ll_path[1600];
        snprintf(ll_path, sizeof ll_path, "%s.ll", code_obj);
        FILE *fp = fopen(ll_path, "wb");
        bool wrote = fp && lb_write(&L->head, fp) && fputs("\n", fp) >= 0 && lb_write(&L->code, fp) && fputs(tail, fp) >= 0 &&
                     lb_write(dbgh, fp) && lb_write(&L->meta, fp);
        if (fp && fclose(fp)) wrote = false;
        if (!wrote) { diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "cannot write %s", ll_path); return false; }
        LClang job;
        snprintf(job.cmd, sizeof job.cmd, "\"%s\" -c %s -march=x86-64-v3 -Wno-override-module %s -o \"%s\" \"%s\"",
                 clang, llvm_opt_flag(), extra ? extra : "", code_obj, ll_path);
        job.out = malloc(65536);
        ll_clang_thread(&job);
        if (job.code != 0) diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "clang failed on %s:\n%.4000s", ll_path,
                                     job.code == RUN_NOT_STARTED ? "it could not be started" : job.out);
        free(job.out);
        snprintf(link_args, link_cap, "\"%s\"", code_obj);
        return job.code == 0;
    }

    // The functions and aliases of the module, in order.
    const char *code = L->code.p;
    u64 n = L->code.n;
    LChunk *ch = NULL;
    u32 nch = 0, cap = 0;
    for (u64 at = 0; at < n;) {
        const char *line = code + at;
        const char *nl = memchr(line, '\n', n - at);
        u64 line_end = nl ? (u64)(nl - code) + 1 : n;
        if (nch == cap) { cap = cap ? cap * 2 : 4096; ch = realloc(ch, sizeof(LChunk) * cap); }
        if (!strncmp(line, "define ", 7)) {
            const char *a = strchr(line, '@');
            u64 end = line_end;
            while (end < n) {   // to the line "}"
                const char *l2 = code + end, *nl2 = memchr(l2, '\n', n - end);
                end = nl2 ? (u64)(nl2 - code) + 1 : n;
                if (l2[0] == '}' && (l2[1] == '\n' || l2[1] == '\r')) break;
            }
            LChunk k = { at, end, NULL, 0, -1, 0, 0 };
            k.name = ll_at_name(a + 1, &k.len);
            ch[nch++] = k;
            at = end;
        } else if (line[0] == '@') {
            LChunk k = { at, line_end, NULL, 0, -2, 0, 0 };
            k.name = ll_at_name(line + 1, &k.len);
            ch[nch++] = k;
            at = line_end;
        } else {
            at = line_end;   // (blank lines between functions)
        }
    }
    // Names to chunks.
    u32 hcap = 64;
    while (hcap < 2 * nch) hcap *= 2;
    i32 *hash = malloc(sizeof(i32) * hcap);
    memset(hash, 0xFF, sizeof(i32) * hcap);
    for (u32 i = 0; i < nch; i++) {
        u32 h = (u32)ll_name_hash(ch[i].name, ch[i].len) & (hcap - 1);
        while (hash[h] >= 0) h = (h + 1) & (hcap - 1);
        hash[h] = (i32)i;
    }
    #define LOOKUP(nm, ln, out) do { \
            out = -1; \
            u32 h_ = (u32)ll_name_hash(nm, ln) & (hcap - 1); \
            while (hash[h_] >= 0) { \
                LChunk *q_ = &ch[hash[h_]]; \
                if (q_->len == (ln) && !memcmp(q_->name, nm, ln)) { out = hash[h_]; break; } \
                h_ = (h_ + 1) & (hcap - 1); \
            } \
        } while (0)
    // Partitions: consecutive functions (the order code generation reached them) of about
    // equal size; an alias goes with its function.
    u64 total = 0, cum = 0;
    for (u32 i = 0; i < nch; i++) if (ch[i].target == -1) total += ch[i].end - ch[i].at;
    for (u32 i = 0; i < nch; i++) {
        if (ch[i].target != -1) continue;
        ch[i].part = (u32)(cum * parts / (total ? total : 1));
        if (ch[i].part >= parts) ch[i].part = parts - 1;
        cum += ch[i].end - ch[i].at;
    }
    for (u32 i = 0; i < nch; i++) {
        if (ch[i].target != -2) continue;
        const char *t = strstr(code + ch[i].at, "ptr @");
        i32 j = -1;
        if (t && t < code + ch[i].end) { u32 ln; const char *nm = ll_at_name(t + 5, &ln); LOOKUP(nm, ln, j); }
        ch[i].target = j;
        ch[i].part = j >= 0 ? ch[j].part : 0;
    }
    // Metadata lines by number.
    u32 mcount = L->md + 1;
    u64 *moff = calloc(mcount + 1, sizeof(u64)), *mend = calloc(mcount + 1, sizeof(u64));
    for (u64 at = 0; at < L->meta.n;) {
        const char *line = L->meta.p + at;
        const char *nl = memchr(line, '\n', L->meta.n - at);
        u64 e = nl ? (u64)(nl - L->meta.p) + 1 : L->meta.n;
        u32 id = (u32)strtoul(line + 1, NULL, 10);
        if (line[0] == '!' && id < mcount) { moff[id] = at; mend[id] = e; }
        at = e;
    }
    u8 *want = malloc(mcount + 1);
    u32 *stack = malloc(sizeof(u32) * (mcount + 1));
    LClang *jobs = calloc(parts, sizeof(LClang));
    HANDLE *threads = calloc(parts, sizeof(HANDLE));
    bool ok = true;
    char *path = malloc(1700);
    u32 la = (u32)snprintf(link_args, link_cap, "");
    for (u32 p = 0; p < parts && ok; p++) {
        LBuf decl = { 0 };
        memset(want, 0, mcount + 1);
        u32 sp = 0;
        ll_md_refs(dbgh->p, dbgh->n, want, mcount, stack, &sp);
        for (u32 i = 0; i < nch; i++) {
            if (ch[i].part != p) continue;
            const char *s = code + ch[i].at, *e = code + ch[i].end;
            ll_md_refs(s, (u64)(e - s), want, mcount, stack, &sp);
            if (ch[i].target != -1) continue;
            // Functions of other partitions it calls or takes the address of: declared.
            for (const char *q = s; (q = memchr(q, '@', (size_t)(e - q))) != NULL; q++) {
                if (q[1] != '"') continue;
                u32 ln;
                const char *nm = ll_at_name(q + 1, &ln);
                i32 j;
                LOOKUP(nm, ln, j);
                if (j < 0 || ch[j].part == p || ch[j].stamp == p + 1 || ch[j].target != -1) continue;
                ch[j].stamp = p + 1;
                const char *d = code + ch[j].at, *open = ch[j].name + ch[j].len + 1;   // (after the quoted name: it may hold parentheses)
                int depth = 0;
                const char *close = open;
                for (; *close; close++) {
                    if (*close == '(') depth++;
                    else if (*close == ')' && --depth == 0) break;
                }
                const char *body = strncmp(d, "define internal ", 16) ? d + 7 : d + 16;
                lb_put(&decl, "declare ");
                lb_printf(&decl, "%.*s\n", (int)(close + 1 - body), body);
            }
        }
        while (sp) {
            u32 id = stack[--sp];
            if (mend[id]) ll_md_refs(L->meta.p + moff[id], mend[id] - moff[id], want, mcount, stack, &sp);
        }
        snprintf(path, 1700, "%s.%u.ll", code_obj, p);
        FILE *fp = fopen(path, "wb");
        bool wrote = fp && lb_write(&L->head, fp) && lb_write(&decl, fp) && fputs("\n", fp) >= 0;
        for (u32 i = 0; i < nch && wrote; i++) {
            if (ch[i].part != p) continue;
            const char *s = code + ch[i].at;
            u64 len = ch[i].end - ch[i].at;
            if (!strncmp(s, "define internal ", 16)) {   // (other partitions may call it: external until the link)
                wrote = fwrite("define ", 1, 7, fp) == 7;
                s += 16;
                len -= 16;
            }
            wrote = wrote && fwrite(s, 1, len, fp) == len && fputs("\n", fp) >= 0;
        }
        wrote = wrote && fputs(tail, fp) >= 0 && lb_write(dbgh, fp);
        for (u32 id = 0; id < mcount && wrote; id++) if (want[id] && mend[id]) wrote = fwrite(L->meta.p + moff[id], 1, mend[id] - moff[id], fp) == mend[id] - moff[id];
        if (fp && fclose(fp)) wrote = false;
        free(decl.p);
        if (!wrote) { diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "cannot write %s", path); ok = false; break; }
        char obj[1700];
        snprintf(obj, sizeof obj, "%s.%u.obj", code_obj, p);
        snprintf(jobs[p].cmd, sizeof jobs[p].cmd, "\"%s\" -c %s -flto=thin -march=x86-64-v3 -Wno-override-module %s -o \"%s\" \"%s\"",
                 clang, llvm_opt_flag(), extra ? extra : "", obj, path);
        jobs[p].out = malloc(65536);
        threads[p] = CreateThread(NULL, 0, ll_clang_thread, &jobs[p], 0, NULL);
        if (!threads[p]) ll_clang_thread(&jobs[p]);
        if ((u64)la + strlen(obj) + 4 < link_cap) la += (u32)snprintf(link_args + la, link_cap - la, "\"%s\" ", obj);
    }
    #undef LOOKUP
    for (u32 p = 0; p < parts; p++) {
        if (threads[p]) { WaitForSingleObject(threads[p], INFINITE); CloseHandle(threads[p]); }
        if (jobs[p].out && jobs[p].code != 0 && ok) {
            diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "clang failed on %s.%u.ll:\n%.4000s", code_obj, p,
                      jobs[p].code == RUN_NOT_STARTED ? "it could not be started" : jobs[p].out);
            ok = false;
        }
        free(jobs[p].out);
    }
    // The link optimizes across the partitions (ThinLTO, as the clangs' -O level) and caches.
    char dir[1600];
    snprintf(dir, sizeof dir, "%s", code_obj);
    char *slash = strrchr(dir, '\\');
    if (slash) *slash = 0;
    const char *o = llvm_opt_flag();
    char lvl = o[2] == 's' || o[2] == '0' ? '2' : o[2] == '1' ? '1' : o[2];
    const char *lto = getenv("LANE_LLVM_LTO_FLAGS");   // (more for lld-link's ThinLTO, e.g. /mllvm:-import-instr-limit=N)
    if ((u64)la + strlen(dir) + 96 + (lto ? strlen(lto) : 0) < link_cap)
        snprintf(link_args + la, link_cap - la, "/opt:lldlto=%c /opt:lldltojobs=all /lldltocache:\"%s\\lto\" %s", lvl, dir, lto ? lto : "");
    free(jobs);
    free(threads);
    free(path);
    free(want);
    free(stack);
    free(moff);
    free(mend);
    free(hash);
    free(ch);
    return ok;
}

// ---------------------------------------------------------------------------
// lane test --native --release: kernels through LLVM, run in the compiler
//
// A kernel and everything it calls become one LLVM module, compiled by clang to
// a COFF object that is loaded here: its sections copied into one executable
// block, relocations applied, unwind data registered. Its symbols resolve to
// cells in the block (the module's constant data, the table of module
// variables the test runner fills per dispatch) and to the compiler's own copy
// of the runtime's helpers (nh_table), called through jumps placed in the block.

extern void __chkstk(void);

static const void *llvm_jit_helper(const char *name) {
    for (u32 i = 0; i < ARRAY_COUNT(nh_table); i++) if (!strcmp(nh_table[i].name, name)) return nh_table[i].fn;
    static const struct { const char *name; const void *fn; } crt[] = {
        { "memcpy", (const void *)memcpy }, { "memmove", (const void *)memmove }, { "memset", (const void *)memset },
        { "fmodf", (const void *)fmodf }, { "fmod", (const void *)fmod }, { "__chkstk", (const void *)__chkstk },
        { "sqrtf", (const void *)sqrtf }, { "sqrt", (const void *)sqrt }, { "floorf", (const void *)floorf },
        { "floor", (const void *)floor }, { "ceilf", (const void *)ceilf }, { "ceil", (const void *)ceil },
        { "truncf", (const void *)truncf }, { "trunc", (const void *)trunc }, { "roundf", (const void *)roundf },
        { "round", (const void *)round }, { "fmaf", (const void *)fmaf }, { "fma", (const void *)fma },
    };
    for (u32 i = 0; i < ARRAY_COUNT(crt); i++) if (!strcmp(crt[i].name, name)) return crt[i].fn;
    static int fltused;   // (_fltused: the marker MSVC objects that use floating point name)
    if (!strcmp(name, "_fltused")) return &fltused;
    return NULL;
}

#pragma pack(push, 1)
typedef struct CoffSec {
    char name[8];
    u32  vsize, vaddr, raw_size, raw_at, rel_at, lines_at;
    u16  nrel, nlines;
    u32  flags;
} CoffSec;
typedef struct CoffSym {
    union { char short_name[8]; struct { u32 zeros, offset; } l; } n;
    u32 value;
    i16 section;
    u16 type;
    u8  storage, naux;
} CoffSym;
typedef struct CoffRel {
    u32 at, sym;
    u16 type;
} CoffRel;
#pragma pack(pop)

// Loads the COFF object obj (size bytes); *entry: the address of symbol `entry`.
// Cells: the symbols named cell_names, each an 8-byte cell holding cell_values[i].
static bool llvm_jit_load(Checker *c, const u8 *obj, u64 size, const char *entry, void **entry_out,
                          const char **cell_names, const void **cell_values, u32 ncells) {
    if (size < 20) return false;
    u16 nsec, opt;
    u32 symtab, nsym;
    memcpy(&nsec, obj + 2, 2);
    memcpy(&symtab, obj + 8, 4);
    memcpy(&nsym, obj + 12, 4);
    memcpy(&opt, obj + 16, 2);
    if (obj[0] != 0x64 || obj[1] != 0x86 || (u64)symtab + (u64)nsym * 18 + 4 > size) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "internal: clang's object is not an x64 COFF object");
        return false;
    }
    const CoffSec *sec = (const CoffSec *)(obj + 20 + opt);
    const CoffSym *sym = (const CoffSym *)(obj + symtab);
    const char *strtab = (const char *)(obj + symtab + (u64)nsym * 18);
    // Layout: the kept sections, then the cells, then a jump per external function.
    u64 *sec_at = calloc(nsec + 1, sizeof(u64));
    u8 *keep = calloc(nsec + 1, 1);
    u64 at = 0;
    for (u32 i = 0; i < nsec; i++) {
        char nm[9] = { 0 };
        memcpy(nm, sec[i].name, 8);
        if ((sec[i].flags & 0xA00) || !strncmp(nm, ".debug", 6) || !strcmp(nm, ".llvm_addrsig")) continue;
        u32 alog = (sec[i].flags >> 20) & 15;
        u64 align = alog ? 1ull << (alog - 1) : 16;
        at = (at + align - 1) & ~(align - 1);
        sec_at[i] = at;
        keep[i] = 1;
        at += sec[i].raw_size;
    }
    at = (at + 15) & ~15ull;
    u64 cells_at = at;
    at += 8ull * ncells;
    u64 jumps_at = (at + 15) & ~15ull;
    // One jump per undefined symbol that is not a cell (14 bytes: jmp [rip+0]; dq target).
    const void **target = calloc(nsym + 1, sizeof(void *));
    u64 *sym_addr = calloc(nsym + 1, sizeof(u64));
    u32 njumps = 0;
    bool ok = true;
    for (u32 i = 0; i < nsym; i += 1 + sym[i].naux) {
        if (sym[i].section != 0 || sym[i].storage != 2) continue;
        char name[256];
        if (sym[i].n.l.zeros == 0) snprintf(name, sizeof name, "%s", strtab + sym[i].n.l.offset);
        else { memcpy(name, sym[i].n.short_name, 8); name[8] = 0; }
        bool cell = false;
        for (u32 k = 0; k < ncells; k++) if (!strcmp(name, cell_names[k])) { sym_addr[i] = cells_at + 8ull * k; cell = true; }
        if (cell) continue;
        target[i] = llvm_jit_helper(name);
        if (!target[i]) {
            diag_emit(c->diags, DIAG_ERROR, 701, 0, 0, 0, "not supported by the LLVM backend yet: '%s' in a kernel run by lane test", name);
            ok = false;
            continue;
        }
        sym_addr[i] = jumps_at + 16ull * njumps++;
    }
    u64 total = jumps_at + 16ull * njumps;
    u8 *block = ok ? VirtualAlloc(NULL, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) : NULL;
    if (!block) ok = false;
    for (u32 i = 0; ok && i < nsec; i++) {
        if (!keep[i] || !sec[i].raw_at || (sec[i].flags & 0x80)) continue;   // (uninitialized data stays zero)
        memcpy(block + sec_at[i], obj + sec[i].raw_at, sec[i].raw_size);
    }
    for (u32 k = 0; ok && k < ncells; k++) memcpy(block + cells_at + 8ull * k, &cell_values[k], 8);
    for (u32 i = 0, j = 0; ok && i < nsym; i += 1 + sym[i].naux) {
        if (!target[i]) continue;
        u8 *p = block + jumps_at + 16ull * j++;
        p[0] = 0xFF; p[1] = 0x25; memset(p + 2, 0, 4);
        memcpy(p + 6, &target[i], 8);
    }
    // Defined symbols: their section's place in the block.
    for (u32 i = 0; ok && i < nsym; i += 1 + sym[i].naux) {
        if (sym[i].section > 0) {
            if (!keep[sym[i].section - 1]) continue;
            sym_addr[i] = sec_at[sym[i].section - 1] + sym[i].value;
        } else if (sym[i].section == -1) {
            sym_addr[i] = sym[i].value - (u64)(uintptr_t)block;   // (absolute: made relative, added back below)
        }
    }
    *entry_out = NULL;
    for (u32 i = 0; ok && i < nsym; i += 1 + sym[i].naux) {
        char name[256];
        if (sym[i].n.l.zeros == 0) snprintf(name, sizeof name, "%s", strtab + sym[i].n.l.offset);
        else { memcpy(name, sym[i].n.short_name, 8); name[8] = 0; }
        if (sym[i].section > 0 && !strcmp(name, entry)) *entry_out = block + sym_addr[i];
    }
    if (ok && !*entry_out) { diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "internal: no %s in clang's object", entry); ok = false; }
    // Relocations.
    for (u32 i = 0; ok && i < nsec; i++) {
        if (!keep[i]) continue;
        const CoffRel *rel = (const CoffRel *)(obj + sec[i].rel_at);
        u32 nrel = sec[i].nrel;
        if ((sec[i].flags & 0x01000000) && nrel == 0xFFFF) { memcpy(&nrel, obj + sec[i].rel_at, 4); rel++; nrel--; }
        for (u32 r = 0; r < nrel && ok; r++) {
            u8 *p = block + sec_at[i] + rel[r].at;
            u64 S = (u64)(uintptr_t)block + sym_addr[rel[r].sym];
            switch (rel[r].type) {
            case 1: { u64 x; memcpy(&x, p, 8); x += S; memcpy(p, &x, 8); } break;                  // ADDR64
            case 3: { u32 x; memcpy(&x, p, 4); x += (u32)(S - (u64)(uintptr_t)block); memcpy(p, &x, 4); } break;   // ADDR32NB
            case 4: case 5: case 6: case 7: case 8: case 9: {                                      // REL32, REL32_1..5
                i32 x;
                memcpy(&x, p, 4);
                i64 d = (i64)S - (i64)((u64)(uintptr_t)p + 4 + (rel[r].type - 4));
                x += (i32)d;
                memcpy(p, &x, 4);
            } break;
            default:
                diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "internal: relocation type %u in clang's object", rel[r].type);
                ok = false;
            }
        }
    }
    // Unwind data: .pdata, so a fault in the kernel reaches the dispatch's handler.
    for (u32 i = 0; ok && i < nsec; i++) {
        if (!keep[i] || strncmp(sec[i].name, ".pdata", 6)) continue;
        RtlAddFunctionTable((RUNTIME_FUNCTION *)(block + sec_at[i]), sec[i].raw_size / sizeof(RUNTIME_FUNCTION), (DWORD64)(uintptr_t)block);
    }
    DWORD old;
    if (ok) {
        VirtualProtect(block, total, PAGE_EXECUTE_READWRITE, &old);
        FlushInstructionCache(GetCurrentProcess(), block, total);
    } else if (block) {
        VirtualFree(block, 0, MEM_RELEASE);
    }
    free(sec_at);
    free(keep);
    free(target);
    free(sym_addr);
    return ok;
}

// Compiles kernel fi (and what it calls) through LLVM into this process, for lane test --native.
static bool llvm_jit_kernel(Checker *c, IrModule *m, u32 fi, NativeKernel *out) {
    memset(out, 0, sizeof *out);
    NGen *G = arena_item(c->arena, NGen);
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->entry_fi = UINT32_MAX;
    G->global_off = arena_array(c->arena, u32, m->global_count + 1);
    G->global_used = arena_array(c->arena, u8, m->global_count + 1);
    LL *L = calloc(1, sizeof *L);
    L->G = G;
    L->c = c;
    L->m = m;
    L->t = &c->types;
    L->arena = c->arena;
    L->jit = true;
    L->queued = arena_array(c->arena, u8, m->fn_count + 1);
    L->fname = arena_array(c->arena, const char *, m->fn_count + 1);
    L->queue = arena_array(c->arena, u32, m->fn_count + 1);
    L->may_fail = arena_array(c->arena, u8, m->fn_count + 1);
    L->wrapped = arena_array(c->arena, u8, m->fn_count + 1);
    L->thunk = arena_array(c->arena, u8, m->fn_count + 1);
    lb_put(&L->head, "target triple = \"x86_64-pc-windows-msvc\"\n\n");
    lb_put(&L->head, "@__lane_data_p = external global ptr\n@__lane_gtab = external global ptr\n");
    ll_declare(L, "@llvm.memset.p0.i64", "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)");
    ll_queue(L, fi);
    L->wrapped[fi] = 1;
    for (u32 q = 0; q < L->queue_count && !L->failed; q++) ll_function(L, L->queue[q]);
    for (u32 q = 0; q < L->queue_count && !L->failed; q++) if (L->wrapped[L->queue[q]]) ll_kernel_wrapper(L, L->queue[q]);
    for (u32 q = 0; q < L->queue_count && !L->failed; q++) if (L->thunk[L->queue[q]]) ll_fn_thunk(L, L->queue[q]);
    if (!L->failed) lb_printf(&L->code, "@lane_jit_entry = alias void (ptr, ptr, ptr, ptr), ptr @\"lane_kernel#%u\"\n", fi);
    bool ok = !L->failed;
    // The module to a temporary .ll, clang to a temporary object.
    char tmp[MAX_PATH], ll_path[MAX_PATH + 64], obj_path[MAX_PATH + 64], clang[MAX_PATH];
    static volatile LONG serial;
    DWORD tn = GetTempPathA(MAX_PATH, tmp);
    LONG k = InterlockedIncrement(&serial);
    snprintf(ll_path, sizeof ll_path, "%slane-jit-%lu-%ld.ll", tmp, (unsigned long)GetCurrentProcessId(), k);
    snprintf(obj_path, sizeof obj_path, "%slane-jit-%lu-%ld.obj", tmp, (unsigned long)GetCurrentProcessId(), k);
    if (ok && (!tn || tn >= MAX_PATH)) ok = false;
    if (ok) {
        const char *tail = LL_ATTRIBUTES
                           "!0 = !{!\"branch_weights\", i32 1, i32 100000}\n!6 = !{!\"branch_weights\", i32 100000, i32 1}\n";
        FILE *fp = fopen(ll_path, "wb");
        ok = fp && lb_write(&L->head, fp) && fputs("\n", fp) >= 0 && lb_write(&L->code, fp) && fputs(tail, fp) >= 0;
        if (fp && fclose(fp)) ok = false;
        if (!ok) diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "cannot write %s", ll_path);
    }
    if (ok && !find_llvm_tool("clang.exe", clang, sizeof clang)) {
        diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "%s", llvm_missing);
        ok = false;
    }
    if (ok) {
        char cmd[4 * MAX_PATH + 512];
        const char *extra = getenv("LANE_LLVM_FLAGS");
        snprintf(cmd, sizeof cmd, "\"%s\" -c %s -march=x86-64-v3 -Wno-override-module %s -o \"%s\" \"%s\"", clang, llvm_opt_flag(),
                 extra ? extra : "", obj_path, ll_path);
        char *outp = malloc(65536);
        u32 code = run_capture(cmd, outp, 65536);
        if (code != 0) {
            diag_emit(c->diags, DIAG_ERROR, 704, 0, 0, 0, "clang failed on %s:\n%.4000s", ll_path, code == RUN_NOT_STARTED ? "it could not be started" : outp);
            ok = false;
        }
        free(outp);
    }
    u8 *obj = NULL;
    u64 obj_size = 0;
    if (ok) {
        FILE *fp = fopen(obj_path, "rb");
        if (fp && !fseek(fp, 0, SEEK_END)) {
            long n = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            obj = malloc((size_t)n + 1);
            if (n > 0 && fread(obj, 1, (size_t)n, fp) == (size_t)n) obj_size = (u64)n;
        }
        if (fp) fclose(fp);
        ok = obj_size > 0;
    }
    if (ok) {
        out->global_table = arena_array(c->arena, u8 *, m->global_count + 1);
        const char *names[2] = { "__lane_data_p", "__lane_gtab" };
        const void *values[2] = { m->data, out->global_table };
        void *entry = NULL;
        ok = llvm_jit_load(c, obj, obj_size, "lane_jit_entry", &entry, names, values, 2);
        out->fn = (NativeFn)entry;
    }
    if (ok) {
        // Arguments: memory layout, each at a 16-byte boundary (ll_kernel_wrapper).
        IrFunc *kf = m->fns[fi];
        u64 off = 0;
        for (u32 i = 0; i < kf->param_count && i < 64; i++) {
            out->param_off[i] = (u32)off;
            off += (type_size(c, kf->param_types[i]) + 15) & ~15ull;
        }
        out->args_size = (u32)off;
        out->mem_args = true;
        out->globals = arena_array(c->arena, u32, m->global_count + 1);
        for (u32 g = 0; g < m->global_count; g++) if (G->global_used[g]) out->globals[out->global_count++] = g;
    }
    if (!getenv("LANE_LLVM_KEEP")) { DeleteFileA(ll_path); DeleteFileA(obj_path); }
    free(obj);
    free(L->head.p);
    free(L->code.p);
    free(L->entry.p);
    free(L->meta.p);
    free(L->dbg_paths);
    free(L->dbg_files);
    free(L);
    return ok;
}
