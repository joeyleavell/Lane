// check_expr.c: expression checking, conversions and builtins.

typedef struct Val {
    u32      node;         // the expression this value came from (0: none)
    TypeId   type;
    u8       varying;
    u8       pattern;      // PAT_*: how a varying integer relates to the lane index
    u16      flags;        // VF_*
    u32      local;        // lvalues rooted in a local: local index + 1
    u32      ref;          // VF_FN: symbol, VF_MODULE: module, VF_BUILTIN: builtin id
    ConstVal cv;
} Val;

enum {
    VF_CONST     = 1 << 0,   // cv holds a compile-time value
    VF_LVALUE    = 1 << 1,
    VF_MUTABLE   = 1 << 2,   // lvalue may be assigned
    VF_MEMORY    = 1 << 3,   // lvalue is in memory (slice, pointer, global, group_shared)
    VF_TYPE      = 1 << 4,   // the expression names a type
    VF_BITS      = 1 << 5,   // x.bits view
    VF_MODULE    = 1 << 6,
    VF_FN        = 1 << 7,
    VF_BUILTIN   = 1 << 8,
    VF_UNDEF     = 1 << 9,
    VF_CONST_MEM = 1 << 10,  // lvalue is read-only memory ([]const T, *const T)
    VF_BITFIELD  = 1 << 11,  // lvalue is a bit range or packed field: assignable, no address
    VF_CONST_DATA = 1 << 12, // a module constant, or part of one: not an lvalue, but stored for good, so it can be sliced
};

static Val check_expr(Checker *c, u32 n, TypeId want);
static TypeId resolve_type_q(Checker *c, u32 n, u8 *qual);
static TypeId resolve_type(Checker *c, u32 n);
static void resolve_symbol(Checker *c, u32 sym);
static void record_call(Checker *c, u32 callee);
static u32 instantiate(Checker *c, u32 sym, u32 call, u32 args);
static void check_fstring(Checker *c, u32 n);   // fstring.c
static Val check_meta(Checker *c, u16 b, u32 n, u32 args, u32 decl_sym);   // meta.c
static Val check_cpu(Checker *c, u16 b, u32 n, u32 args, u32 decl_sym);    // threads.c
static Val check_atomic(Checker *c, u16 b, u32 n, u32 args);                // threads.c

static Val v_error(Checker *c) { return (Val){ .type = c->types.t_error }; }
static bool v_err(Checker *c, Val v) { return ty_is_error(&c->types, v.type); }
static Val v_rvalue(TypeId t, bool varying) { return (Val){ .type = t, .varying = varying }; }

// ---------------------------------------------------------------------------
// Builtins

// BF_CROSS: works across the gang, so it needs a fixed gang size (not in stages).
// BF_FRAGMENT: needs a fragment's 2x2 quad (fragment stages and the spmd fns they call).
enum { BF_SPMD = 1, BF_KERNEL = 2, BF_ATTR = 4, BF_CROSS = 8, BF_FRAGMENT = 16 };

#define LANE_BUILTINS(X) \
    X(LEN, "len", 0) X(SELECT, "select", 0) \
    X(ANY, "any", BF_SPMD) X(ALL, "all", BF_SPMD) X(NONE, "none", BF_SPMD) \
    X(BALLOT, "ballot", BF_SPMD | BF_CROSS) \
    X(REDUCE_ADD, "reduce_add", BF_SPMD | BF_CROSS) X(REDUCE_MIN, "reduce_min", BF_SPMD | BF_CROSS) \
    X(REDUCE_MAX, "reduce_max", BF_SPMD | BF_CROSS) X(REDUCE_AND, "reduce_and", BF_SPMD | BF_CROSS) \
    X(REDUCE_OR, "reduce_or", BF_SPMD | BF_CROSS) X(PREFIX_ADD, "prefix_add", BF_SPMD | BF_CROSS) \
    X(BROADCAST_FIRST, "broadcast_first", BF_SPMD | BF_CROSS) X(EXTRACT, "extract", BF_SPMD | BF_CROSS) \
    X(SHUFFLE, "shuffle", BF_SPMD | BF_CROSS) X(ROTATE, "rotate", BF_SPMD | BF_CROSS) \
    X(ACTIVE_COUNT, "active_count", BF_SPMD | BF_CROSS) X(FIRST_ACTIVE, "first_active", BF_SPMD | BF_CROSS) \
    X(GATHER, "gather", BF_SPMD) X(SCATTER, "scatter", BF_SPMD) \
    X(POPCOUNT, "popcount", 0) X(CLZ, "clz", 0) X(CTZ, "ctz", 0) X(BIT_REVERSE, "bit_reverse", 0) \
    X(BYTE_SWAP, "byte_swap", 0) X(ROTL, "rotl", 0) X(ROTR, "rotr", 0) \
    X(FMA, "fma", 0) X(ABS, "abs", 0) X(SQRT, "sqrt", 0) X(MIN, "min", 0) X(MAX, "max", 0) \
    X(CLAMP, "clamp", 0) X(DOT, "dot", 0) X(CROSS, "cross", 0) X(LENGTH, "length", 0) \
    X(NORMALIZE, "normalize", 0) X(FLOOR, "floor", 0) X(CEIL, "ceil", 0) X(ROUND, "round", 0) \
    X(SIN, "sin", 0) X(COS, "cos", 0) X(TAN, "tan", 0) X(EXP, "exp", 0) X(LOG, "log", 0) X(POW, "pow", 0) \
    X(FRACT, "fract", 0) X(ATAN2, "atan2", 0) \
    X(TRUNC, "trunc", 0) X(SAT, "sat", 0) X(BITCAST, "bitcast", 0) X(CONCAT, "concat", 0) \
    X(SLICE, "slice", 0) X(PTR_CAST, "ptr_cast", 0) X(SIZE_OF, "size_of", 0) X(ALIGN_OF, "align_of", 0) \
    X(OFFSET_OF, "offset_of", 0) X(TAG_OF, "tag_of", 0) \
    X(EXPECT, "expect", 0) X(STATIC_ASSERT, "static_assert", 0) \
    X(GROUP_BARRIER, "group_barrier", BF_KERNEL) \
    X(SAMPLE_LOD, "sample_lod", 0) X(LOAD, "load", 0) X(STORE, "store", 0) \
    X(SAMPLE, "sample", BF_SPMD | BF_FRAGMENT) X(DDX, "ddx", BF_SPMD | BF_FRAGMENT) \
    X(DDY, "ddy", BF_SPMD | BF_FRAGMENT) X(FWIDTH, "fwidth", BF_SPMD | BF_FRAGMENT) \
    X(CPU_DISPATCH, "cpu.dispatch", BF_ATTR) X(GPU_RUN, "gpu.run", BF_ATTR) \
    X(GPU_COMPUTE_PASS, "gpu.compute_pass", BF_ATTR) X(GPU_READS, "gpu.reads", BF_ATTR) \
    X(GPU_WRITES, "gpu.writes", BF_ATTR) \
    X(GPU_TEXTURE1D, "gpu.texture1d", BF_ATTR) X(GPU_TEXTURE2D, "gpu.texture2d", BF_ATTR) \
    X(GPU_TEXTURE3D, "gpu.texture3d", BF_ATTR) X(GPU_SAMPLER, "gpu.sampler", BF_ATTR) \
    X(GPU_SPIRV, "gpu.spirv", BF_ATTR) X(GPU_KERNEL_INFO, "gpu.kernel_info", BF_ATTR) \
    X(GPU_PUSH_CONSTANTS, "gpu.push_constants", BF_ATTR) X(GPU_STAGE_INFO, "gpu.stage_info", BF_ATTR) \
    X(GPU_CHECK_PIPELINE, "gpu.check_pipeline", BF_ATTR) \
    X(GPU_RAY_QUERY, "gpu.ray_query", BF_ATTR | BF_SPMD) X(GPU_PROCEED, "gpu.proceed", BF_ATTR | BF_SPMD) \
    X(GPU_CANDIDATE, "gpu.candidate", BF_ATTR | BF_SPMD) X(GPU_ACCEPT, "gpu.accept", BF_ATTR | BF_SPMD) \
    X(GPU_STOP, "gpu.stop", BF_ATTR | BF_SPMD) X(GPU_COMMITTED, "gpu.committed", BF_ATTR | BF_SPMD) \
    X(META_KIND, "meta.kind", BF_ATTR) X(META_TYPE_NAME, "meta.type_name", BF_ATTR) \
    X(META_ELEM_TYPE, "meta.elem_type", BF_ATTR) X(META_COUNT, "meta.count", BF_ATTR) \
    X(META_FIELD_COUNT, "meta.field_count", BF_ATTR) X(META_FIELD_NAME, "meta.field_name", BF_ATTR) \
    X(META_FIELD_TYPE, "meta.field_type", BF_ATTR) X(META_FIELD_OFFSET, "meta.field_offset", BF_ATTR) \
    X(META_FIELD, "meta.field", BF_ATTR) X(META_HAS_ATTR, "meta.has_attr", BF_ATTR) X(META_ATTR, "meta.attr", BF_ATTR) \
    X(META_VARIANT_COUNT, "meta.variant_count", BF_ATTR) X(META_VARIANT_NAME, "meta.variant_name", BF_ATTR) \
    X(META_VARIANT, "meta.variant", BF_ATTR) X(META_NAME_OF, "meta.name_of", BF_ATTR) \
    X(META_FROM_NAME, "meta.from_name", BF_ATTR) \
    X(CPU_ATOMIC_LOAD, "cpu.atomic_load", BF_ATTR) X(CPU_ATOMIC_STORE, "cpu.atomic_store", BF_ATTR) \
    X(CPU_ATOMIC_ADD, "cpu.atomic_add", BF_ATTR) X(CPU_ATOMIC_EXCHANGE, "cpu.atomic_exchange", BF_ATTR) \
    X(CPU_ATOMIC_CAS, "cpu.atomic_cas", BF_ATTR) X(CPU_SPAWN, "cpu.spawn", BF_ATTR) \
    X(ATOMIC_ADD, "atomic_add", BF_SPMD) X(ATOMIC_MIN, "atomic_min", BF_SPMD) X(ATOMIC_MAX, "atomic_max", BF_SPMD) \
    X(ATOMIC_AND, "atomic_and", BF_SPMD) X(ATOMIC_OR, "atomic_or", BF_SPMD) X(ATOMIC_XOR, "atomic_xor", BF_SPMD) \
    X(ATOMIC_EXCHANGE, "atomic_exchange", BF_SPMD) X(ATOMIC_CAS, "atomic_cas", BF_SPMD) \
    X(SAMPLE_CMP, "sample_cmp", BF_SPMD | BF_FRAGMENT) X(SAMPLE_CMP_LOD, "sample_cmp_lod", 0) \
    X(GATHER4, "gather4", 0) X(GATHER4_CMP, "gather4_cmp", 0)

enum {
    B_INVALID,
#define X(id, name, flags) B_##id,
    LANE_BUILTINS(X)
#undef X
    B_COUNT
};

static const struct { const char *name; u8 flags; } builtin_info[B_COUNT] = {
    [B_INVALID] = { "", 0 },
#define X(id, name, flags) [B_##id] = { name, flags },
    LANE_BUILTINS(X)
#undef X
};

static u16 builtin_lookup(Str name, bool qualified) {
    for (u16 i = 1; i < B_COUNT; i++) {
        bool attr = (builtin_info[i].flags & BF_ATTR) != 0;
        if (attr != qualified) continue;
        if (str_eq(name, (Str){ builtin_info[i].name, (i64)strlen(builtin_info[i].name) })) return i;
    }
    return 0;
}

// The parts of a ray query (std/gpu/ray.lane). Only the SPIR-V backend has them.
static bool builtin_traces(u32 b) { return b >= B_GPU_RAY_QUERY && b <= B_GPU_COMMITTED; }

static u16 builtin_by_qualified_name(Str name) { return builtin_lookup(name, true); }

// ---------------------------------------------------------------------------
// Literals

static ConstVal parse_int_literal(Checker *c, u32 n, bool *overflow) {
    Str s = node_str(c, n);
    u64 base = 10, v = 0;
    i64 i = 0;
    *overflow = false;
    if (s.len >= 3 && s.ptr[0] == '\'') {   // a character literal (the lexer checked its form)
        char ch = s.ptr[1];
        if (ch == '\\') {
            char e = s.ptr[2];
            if (e == 'x') {
                for (i64 k = 3; k < 5 && k < s.len; k++) {
                    char h = s.ptr[k];
                    v = v * 16 + (u64)(h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h - 'A' + 10);
                }
            } else {
                v = e == 'n' ? 10 : e == 't' ? 9 : e == 'r' ? 13 : e == '0' ? 0 : (u64)(u8)e;   // \\ \' \"
            }
        } else {
            v = (u64)(u8)ch;
        }
        return (ConstVal){ .kind = CV_INT, .i = (i64)v, .big = false };
    }
    if (s.len > 2 && s.ptr[0] == '0') {
        char p = s.ptr[1];
        if (p == 'x' || p == 'X') { base = 16; i = 2; }
        else if (p == 'b' || p == 'B') { base = 2; i = 2; }
        else if (p == 'o' || p == 'O') { base = 8; i = 2; }
    }
    *overflow = false;
    for (; i < s.len; i++) {
        char ch = s.ptr[i];
        if (ch == '_') continue;
        u64 d = (ch >= '0' && ch <= '9') ? (u64)(ch - '0') : (ch >= 'a' && ch <= 'f') ? (u64)(ch - 'a' + 10)
              : (ch >= 'A' && ch <= 'F') ? (u64)(ch - 'A' + 10) : 99;
        if (d >= base) break;   // malformed literals were already reported by the lexer
        if (v > (UINT64_MAX - d) / base) { *overflow = true; break; }
        v = v * base + d;
    }
    return (ConstVal){ .kind = CV_INT, .i = (i64)v, .big = v > (u64)INT64_MAX };
}

// ---------------------------------------------------------------------------
// Conversions

static bool v_is_value(Checker *c, Val v, u32 n) {
    if (v.flags & VF_TYPE) { error_at(c, n, DIAG_TYPE_MISMATCH, "a type is not a value here"); return false; }
    if (v.flags & VF_MODULE) { error_at(c, n, DIAG_TYPE_MISMATCH, "a module is not a value"); return false; }
    if (v.flags & VF_BUILTIN) { error_at(c, n, DIAG_TYPE_MISMATCH, "builtin '%s' must be called", builtin_info[v.ref].name); return false; }
    if (v.flags & VF_FN) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "a function is a value only where a function type is expected "
                 "(let f: fn(u32) -> u32 = name;), or passed to cpu.dispatch, cpu.spawn, gpu.run or gpu.compute_pass");
        return false;
    }
    if (v.type == c->types.t_void) { error_at(c, n, DIAG_TYPE_MISMATCH, "this call returns no value"); return false; }
    return true;
}

// Implicit conversion of `v` to `to` (spec §5.3). Reports and still returns a
// value of type `to`, so one mistake produces one diagnostic.
static Val coerce_inner(Checker *c, Val v, TypeId to, u32 n);

// Implicit conversion; also records the converted type on the value's node,
// which tells lowering where to convert.
static Val coerce(Checker *c, Val v, TypeId to, u32 n) {
    Val r = coerce_inner(c, v, to, n);
    if (v.node && to && !v_err(c, r)) ninfo(c, v.node)->final = r.type;
    return r;
}

static void retype(Checker *c, Val *v, TypeId to) {
    v->type = to;
    if (v->node) ninfo(c, v->node)->final = to;
}

static Val coerce_inner(Checker *c, Val v, TypeId to, u32 n) {
    Types *t = &c->types;
    if (!to) return v;
    if (ty_is_error(t, to) || v_err(c, v)) { v.type = t->t_error; return v; }
    if (v.flags & VF_UNDEF) { v.type = to; return v; }
    if (!v_is_value(c, v, n)) return v_error(c);
    v.flags &= (u16)~(VF_BITS);
    if (v.type == to) return v;

    char a[96], b[96];
    TypeKind fk = type_kind(t, v.type), tk = type_kind(t, to);
    if (fk == TY_UNTYPED_INT && tk == TY_INT) {
        if (v.cv.kind == CV_INT && !const_fits(v.cv, ty_bits(t, to), ty_is_signed(t, to))) {
            char num[32];
            const_print(v.cv, num, sizeof num);
            error_at(c, n, DIAG_DOES_NOT_FIT, "value %s does not fit in %s", num, TN(c, to, b));
        }
        v.type = to;
        return v;
    }
    if (fk == TY_UNTYPED_INT && tk == TY_FLOAT) { v.type = to; v.cv.kind = CV_NONE; v.flags &= (u16)~VF_CONST; return v; }
    if (fk == TY_UNTYPED_FLOAT && tk == TY_FLOAT) { v.type = to; return v; }
    if (fk == TY_INT && tk == TY_INT) {
        if (int_widens_to(t, v.type, to)) {
            if (v.cv.kind == CV_INT) v.cv.i = const_wrap(v.cv.i, ty_bits(t, to), ty_is_signed(t, to));
            v.type = to;
            return v;
        }
        if (ty_bits(t, v.type) == ty_bits(t, to)) {
            error_at(c, n, DIAG_DOES_NOT_FIT, "%s does not convert implicitly to %s (the sign differs); use bitcast(%s, x)",
                     TN(c, v.type, a), TN(c, to, b), b);
        } else {
            error_at(c, n, DIAG_DOES_NOT_FIT,
                     "%s does not fit in %s; narrow explicitly with trunc(%s, x) or sat(%s, x)",
                     TN(c, v.type, a), TN(c, to, b), b, b);
        }
        v.type = to;
        return v;
    }
    if ((fk == TY_PTR || fk == TY_SLICE) && fk == tk && type_get(t, v.type)->elem == type_get(t, to)->elem &&
        (type_get(t, to)->flags & TF_CONST)) {
        v.type = to;
        return v;
    }
    // Any pointer is a *const void (C's const void *); a writable one is also a *void.
    if (fk == TY_PTR && tk == TY_PTR && type_kind(t, type_get(t, to)->elem) == TY_VOID &&
        ((type_get(t, to)->flags & TF_CONST) || !(type_get(t, v.type)->flags & TF_CONST))) {
        v.type = to;
        return v;
    }
    // A writable texture can be read and sampled: rwtex2d<T> -> tex2d<T>.
    if (fk == TY_TEXTURE && tk == TY_TEXTURE && (type_get(t, v.type)->flags & TF_RW) && !(type_get(t, to)->flags & TF_RW) &&
        type_get(t, v.type)->elem == type_get(t, to)->elem && type_get(t, v.type)->bits == type_get(t, to)->bits) {
        v.type = to;
        return v;
    }
    error_at(c, n, DIAG_TYPE_MISMATCH, "expected %s, found %s", TN(c, to, b), TN(c, v.type, a));
    v.type = to;
    return v;
}

// Gives an untyped literal its default type: integers become i32, floats f32.
static Val default_type(Checker *c, Val v, u32 n) {
    TypeKind k = type_kind(&c->types, v.type);
    if (k == TY_UNTYPED_INT) return coerce(c, v, c->types.t_i32, n);
    if (k == TY_UNTYPED_FLOAT) return coerce(c, v, c->types.t_f32, n);
    return v;
}

static Val fn_value(Checker *c, Val v, TypeId want, u32 n);

static Val check_value(Checker *c, u32 n, TypeId want) {
    Val v = check_expr(c, n, want);
    if (v_err(c, v)) return v;
    if (v.flags & VF_UNDEF) return v;
    if ((v.flags & VF_FN) && want && type_kind(&c->types, want) == TY_FNPTR) return fn_value(c, v, want, n);
    if (!v_is_value(c, v, n)) return v_error(c);
    if (v.type == c->types.t_ray_query && c->query_init != n) {
        error_at(c, n, DIAG_RAY_QUERY, "a ray query stays in the 'let' that names it (let q = gpu.ray_query(...);): it cannot "
                 "be copied, stored, passed or returned");
        return v_error(c);
    }
    return v;
}

// A number that is not a constant yet (it calls a function, say) gets its
// value by running it at compile time. Anything else is returned unchanged.
static Val comptime_value(Checker *c, Val v) {
    if ((v.flags & VF_CONST) || v_err(c, v) || !v.node || v.varying) return v;
    TypeKind k = type_kind(&c->types, v.type);
    if (k != TY_INT && k != TY_BOOL && k != TY_ENUM) return v;
    if (comptime_blocker(c, v.node)) return v;   // uses a runtime value: the caller says what it needed
    u8 buf[16] = {0};
    if (!comptime_eval(c, v.node, v.type, buf)) return v_error(c);
    i64 x = const_from_bytes(&c->types, c->syms, v.type, buf);
    v.flags |= VF_CONST;
    v.cv = (ConstVal){ .kind = (u8)(k == TY_BOOL ? CV_BOOL : CV_INT), .i = x };
    NodeInfo *ni = ninfo(c, v.node);
    ni->flags |= VF_CONST;
    ni->cv = x;
    return v;
}

static void require_uniform(Checker *c, Val v, u32 n, const char *what) {
    if (v.varying && !v_err(c, v)) {
        error_at(c, n, DIAG_VARYING_TO_UNIFORM,
                 "%s must be uniform, but this value is varying; reduce it first (reduce_*, broadcast_first, extract)",
                 what);
    }
}

// Both operands to one type, broadcasting scalars into vectors where allowed.
static TypeId unify(Checker *c, Val *a, Val *b, u32 n, bool broadcast) {
    Types *t = &c->types;
    if (v_err(c, *a) || v_err(c, *b)) return t->t_error;
    if (a->type == b->type) return a->type;
    bool ua = ty_is_untyped(t, a->type), ub = ty_is_untyped(t, b->type);
    if (ua && ub) {
        TypeId r = (type_kind(t, a->type) == TY_UNTYPED_FLOAT || type_kind(t, b->type) == TY_UNTYPED_FLOAT)
                       ? t->t_untyped_float : t->t_untyped_int;
        if (r == t->t_untyped_float) { a->cv.kind = b->cv.kind = CV_NONE; a->type = b->type = r; }
        return r;
    }
    if (ua || ub) {
        Val *lit = ua ? a : b, *typed = ua ? b : a;
        TypeId target = ty_scalar(t, typed->type);
        if (ty_is_numeric_scalar(t, target) && !(type_kind(t, lit->type) == TY_UNTYPED_FLOAT && ty_is_int(t, target))) {
            *lit = coerce(c, *lit, target, n);
            if (lit->type == typed->type) return typed->type;
            return typed->type;   // scalar literal broadcast into a vector or matrix
        }
    }
    TypeId ta = a->type, tb = b->type;
    if (broadcast) {
        TypeKind ka = type_kind(t, ta), kb = type_kind(t, tb);
        if ((ka == TY_VECTOR || ka == TY_MATRIX) && type_get(t, ta)->elem == tb) return ta;
        if ((kb == TY_VECTOR || kb == TY_MATRIX) && type_get(t, tb)->elem == ta) return tb;
    }
    if (ty_is_int(t, ta) && ty_is_int(t, tb)) {
        if (int_widens_to(t, ta, tb)) { retype(c, a, tb); return tb; }
        if (int_widens_to(t, tb, ta)) { retype(c, b, ta); return ta; }
    }
    char x[96], y[96];
    error_at(c, n, DIAG_MIXED_OPERANDS, "mixed operand types %s and %s; convert one side explicitly",
             TN(c, ta, x), TN(c, tb, y));
    return t->t_error;
}

// ---------------------------------------------------------------------------
// Operators

static i64 fold_int(Checker *c, TokenKind op, i64 x, i64 y, TypeId ty, bool *ok) {
    Types *t = &c->types;
    bool untyped = type_kind(t, ty) == TY_UNTYPED_INT;
    u32 bits = untyped ? 64 : ty_bits(t, ty);
    bool sgn = untyped ? true : ty_is_signed(t, ty);
    u64 ux = (u64)x, uy = (u64)y;
    i64 r = 0;
    *ok = true;
    switch (op) {
    case TOK_PLUS:    r = (i64)(ux + uy); break;
    case TOK_MINUS:   r = (i64)(ux - uy); break;
    case TOK_STAR:    r = (i64)(ux * uy); break;
    case TOK_SLASH:   r = y == 0 ? 0 : sgn ? (x == INT64_MIN && y == -1 ? x : x / y) : (i64)(ux / uy); break;
    case TOK_PERCENT: r = y == 0 ? x : sgn ? (y == -1 ? 0 : x % y) : (i64)(ux % uy); break;
    case TOK_AMP:     r = x & y; break;
    case TOK_PIPE:    r = x | y; break;
    case TOK_CARET:   r = x ^ y; break;
    case TOK_LSHIFT:  r = uy >= bits ? 0 : (i64)(ux << uy); break;
    case TOK_RSHIFT:
        if (sgn) r = uy >= bits ? (x < 0 ? -1 : 0) : x >> uy;
        else r = uy >= bits ? 0 : (i64)(ux >> uy);
        break;
    default: *ok = false; return 0;
    }
    return untyped ? r : const_wrap(r, bits, sgn);
}

static bool fold_compare(Checker *c, TokenKind op, i64 x, i64 y, TypeId ty) {
    bool sgn = type_kind(&c->types, ty) == TY_UNTYPED_INT || ty_is_signed(&c->types, ty);
    int cmp = sgn ? (x < y ? -1 : x > y) : ((u64)x < (u64)y ? -1 : (u64)x > (u64)y);
    switch (op) {
    case TOK_EQ_EQ:  return cmp == 0;
    case TOK_NOT_EQ: return cmp != 0;
    case TOK_LT:     return cmp < 0;
    case TOK_LT_EQ:  return cmp <= 0;
    case TOK_GT:     return cmp > 0;
    default:         return cmp >= 0;
    }
}

static TypeId bool_like(Checker *c, TypeId operand) {
    Types *t = &c->types;
    if (type_kind(t, operand) == TY_VECTOR) return type_vector(t, t->t_bool, (u32)type_get(t, operand)->count);
    return t->t_bool;
}

static Val check_binary_vals(Checker *c, TokenKind op, Val a, Val b, u32 n, TypeId want) {
    Types *t = &c->types;
    char x[96], y[96];
    const char *op_text = token_kind_names[op];
    if (v_err(c, a) || v_err(c, b)) return v_error(c);
    bool varying = a.varying || b.varying;
    Val r = v_rvalue(t->t_error, varying);

    switch (op) {
    case TOK_PLUS: case TOK_MINUS: case TOK_STAR: case TOK_SLASH: case TOK_PERCENT:
    case TOK_SAT_ADD: case TOK_SAT_SUB: case TOK_SAT_MUL: {
        TypeKind ka = type_kind(t, a.type), kb = type_kind(t, b.type);
        bool linalg = op == TOK_STAR && ((ka == TY_MATRIX && (kb == TY_MATRIX || kb == TY_VECTOR)) ||
                                         (ka == TY_VECTOR && kb == TY_MATRIX));
        if (linalg) {
            const Type ta = *type_get(t, a.type), tb = *type_get(t, b.type);
            if (ka == TY_MATRIX && kb == TY_MATRIX && ta.elem == tb.elem && ta.count == tb.bits) {
                r.type = type_matrix(t, ta.elem, (u32)tb.count, ta.bits);
                return r;
            }
            if (ka == TY_MATRIX && kb == TY_VECTOR && ta.elem == tb.elem && ta.count == tb.count) {
                r.type = type_vector(t, ta.elem, ta.bits);
                return r;
            }
            if (ka == TY_VECTOR && kb == TY_MATRIX && ta.elem == tb.elem && ta.count == tb.bits) {
                r.type = type_vector(t, ta.elem, (u32)tb.count);
                return r;
            }
            error_at(c, n, DIAG_MIXED_OPERANDS, "cannot multiply %s by %s: the dimensions do not match",
                     TN(c, a.type, x), TN(c, b.type, y));
            return v_error(c);
        }
        TypeId ty = unify(c, &a, &b, n, true);
        if (ty_is_error(t, ty)) return v_error(c);
        bool sat = op == TOK_SAT_ADD || op == TOK_SAT_SUB || op == TOK_SAT_MUL;
        if (sat ? !ty_is_int_like(t, ty) : !ty_is_numeric(t, ty)) {
            error_at(c, n, DIAG_BAD_OPERATOR, "operator '%s' needs %s, found %s", op_text,
                     sat ? "integers" : "numbers", TN(c, ty, x));
            return v_error(c);
        }
        r.type = ty;
        if ((a.flags & b.flags & VF_CONST) && a.cv.kind == CV_INT && b.cv.kind == CV_INT && !sat) {
            bool ok;
            r.cv = (ConstVal){ .kind = CV_INT, .i = fold_int(c, op, a.cv.i, b.cv.i, ty, &ok) };
            if (ok) r.flags |= VF_CONST;
        }
        if (op == TOK_PLUS && varying) {
            if ((a.pattern == PAT_LINEAR && !b.varying) || (b.pattern == PAT_LINEAR && !a.varying)) r.pattern = PAT_LINEAR;
        } else if (op == TOK_MINUS && a.pattern == PAT_LINEAR && !b.varying) {
            r.pattern = PAT_LINEAR;
        }
        return r;
    }
    case TOK_AMP: case TOK_PIPE: case TOK_CARET: {
        TypeId ty = unify(c, &a, &b, n, true);
        if (ty_is_error(t, ty)) return v_error(c);
        if (!ty_is_int_like(t, ty) && !ty_is_bool_like(t, ty)) {
            error_at(c, n, DIAG_BAD_OPERATOR, "operator '%s' needs integers or bools, found %s", op_text, TN(c, ty, x));
            return v_error(c);
        }
        r.type = ty;
        if ((a.flags & b.flags & VF_CONST) && a.cv.kind == b.cv.kind && a.cv.kind != CV_NONE) {
            bool ok;
            r.cv = (ConstVal){ .kind = a.cv.kind, .i = fold_int(c, op, a.cv.i, b.cv.i, ty, &ok) };
            r.flags |= VF_CONST;
        }
        return r;
    }
    case TOK_LSHIFT: case TOK_RSHIFT: {
        if (!ty_is_int_like(t, a.type) || !ty_is_int_like(t, b.type)) {
            error_at(c, n, DIAG_BAD_OPERATOR, "operator '%s' needs integers, found %s and %s", op_text,
                     TN(c, a.type, x), TN(c, b.type, y));
            return v_error(c);
        }
        if (ty_is_untyped(t, a.type) && !(a.flags & b.flags & VF_CONST)) {
            a = (want && ty_is_int(t, want)) ? coerce(c, a, want, n) : default_type(c, a, n);
        }
        if (ty_is_untyped(t, b.type) && !ty_is_untyped(t, a.type)) b = coerce(c, b, t->t_u32, n);
        r.type = a.type;
        if ((a.flags & b.flags & VF_CONST) && a.cv.kind == CV_INT && b.cv.kind == CV_INT) {
            bool ok;
            r.cv = (ConstVal){ .kind = CV_INT, .i = fold_int(c, op, a.cv.i, b.cv.i, a.type, &ok) };
            r.flags |= VF_CONST;
        }
        return r;
    }
    case TOK_EQ_EQ: case TOK_NOT_EQ: case TOK_LT: case TOK_LT_EQ: case TOK_GT: case TOK_GT_EQ: {
        bool ordered = op != TOK_EQ_EQ && op != TOK_NOT_EQ;
        TypeId ty = unify(c, &a, &b, n, true);
        if (ty_is_error(t, ty)) return v_error(c);
        TypeKind k = type_kind(t, ty_scalar(t, ty));
        bool ok = ty_is_numeric(t, ty) ||
                  (!ordered && (k == TY_BOOL || k == TY_ENUM || k == TY_PTR || k == TY_FNPTR || k == TY_PACKED));
        if (!ok) {
            error_at(c, n, DIAG_BAD_OPERATOR, "operator '%s' cannot compare %s%s", op_text, TN(c, ty, x),
                     k == TY_PACKED ? " (packed structs have == and != only)" : k == TY_STRUCT ? "; compare its fields" : "");
            return v_error(c);
        }
        r.type = bool_like(c, ty);
        if ((a.flags & b.flags & VF_CONST) && a.cv.kind != CV_NONE && a.cv.kind == b.cv.kind) {
            r.cv = (ConstVal){ .kind = CV_BOOL, .i = fold_compare(c, op, a.cv.i, b.cv.i, ty) };
            r.flags |= VF_CONST;
        }
        return r;
    }
    case TOK_AND_AND: case TOK_OR_OR: {
        if (!ty_is_bool_like(t, a.type) || a.type != b.type) {
            // One bool with a vector is refused, not broadcast: 'i < n && v < w' reads as if it
            // skipped the right side, and a vector's && never does.
            TypeId vec = ty_is_bool_like(t, a.type) && ty_is_bool_like(t, b.type)
                             ? (type_kind(t, a.type) == TY_VECTOR ? a.type : b.type) : 0;
            char z[96];
            if (vec && (a.type == t->t_bool || b.type == t->t_bool)) {
                error_at(c, n, DIAG_BAD_OPERATOR, "operator '%s' needs two bools or two bool vectors of one size, found %s and %s; "
                         "write the bool as %s(b)", op_text, TN(c, a.type, x), TN(c, b.type, y), TN(c, vec, z));
            } else {
                error_at(c, n, DIAG_BAD_OPERATOR, "operator '%s' needs bools, found %s and %s", op_text,
                         TN(c, a.type, x), TN(c, b.type, y));
            }
            return v_error(c);
        }
        r.type = a.type;
        if ((a.flags & b.flags & VF_CONST) && a.cv.kind == CV_BOOL && b.cv.kind == CV_BOOL) {
            r.cv = (ConstVal){ .kind = CV_BOOL, .i = op == TOK_AND_AND ? (a.cv.i && b.cv.i) : (a.cv.i || b.cv.i) };
            r.flags |= VF_CONST;
        }
        return r;
    }
    default:
        error_at(c, n, DIAG_BAD_OPERATOR, "unexpected operator '%s'", op_text);
        return v_error(c);
    }
}

// ---------------------------------------------------------------------------
// Names

static Val val_of_symbol(Checker *c, u32 sym, u32 n) {
    Symbol *s = c->syms[sym];
    // A struct or enum is a type from its declaration: naming it (in *S, say)
    // does not need its fields, so a struct can point to itself.
    if (!(s->kind == SYM_TYPE && s->type)) resolve_symbol(c, sym);
    switch ((SymKind)s->kind) {
    case SYM_CONST: {
        Val v = v_rvalue(s->type, false);
        if (s->value.kind != CV_NONE) { v.cv = s->value; v.flags |= VF_CONST; }
        else v.flags |= VF_CONST_DATA;
        return v;
    }
    case SYM_GLOBAL: {
        Val v = v_rvalue(s->type, false);
        v.flags |= VF_LVALUE | VF_MUTABLE | VF_MEMORY;
        return v;
    }
    case SYM_FN: {
        Val v = v_rvalue(type_fn(&c->types, sym), false);
        v.flags |= VF_FN;
        v.ref = sym;
        return v;
    }
    case SYM_TYPE: {
        Val v = v_rvalue(s->type, false);
        v.flags |= VF_TYPE;
        return v;
    }
    case SYM_IMPORT: {
        Val v = v_rvalue(type_module(&c->types, s->import_module), false);
        v.flags |= VF_MODULE;
        v.ref = s->import_module;
        return v;
    }
    default:
        (void)n;
        return v_error(c);
    }
}

static bool spmd_only(Checker *c, u32 n, const char *name) {
    if (in_spmd(c)) return true;
    error_at(c, n, DIAG_VARYING_OUTSIDE, "'%s' is only available in 'spmd fn' and 'kernel' code", name);
    return false;
}

static bool kernel_only(Checker *c, u32 n, const char *name) {
    if (in_kernel(c)) return true;
    error_at(c, n, DIAG_KERNEL_ONLY, "'%s' is only available inside a kernel", name);
    return false;
}

static Val check_ident(Checker *c, u32 n) {
    Types *t = &c->types;
    Str name = node_str(c, n);

    NodeInfo *ni = ninfo(c, n);
    i64 li = find_local(c, name);
    if (li >= 0) {
        Local *l = &c->locals[li];
        ni->kind = NK_LOCAL;
        ni->ref = l->kind;
        ni->ref2 = l->node;
        if (l->kind == LK_TYPE) { Val v = v_rvalue(l->type, false); v.flags |= VF_TYPE; return v; }
        Val v = v_rvalue(l->type, l->varying);
        v.pattern = l->pattern;
        if (l->kind == LK_CONST || (l->kind == LK_LET && l->value.kind != CV_NONE)) {
            if (l->value.kind != CV_NONE) { v.cv = l->value; v.flags |= VF_CONST; }
            else v.flags |= VF_CONST_DATA;   // (a local const that is not a number lives like a let)
        }
        if (l->kind != LK_CONST) {
            v.flags |= VF_LVALUE;
            if (l->mutable_) v.flags |= VF_MUTABLE;
            if (l->kind == LK_SHARED) v.flags |= VF_MEMORY;
            else v.local = (u32)li + 1;
        }
        return v;
    }

    u32 s = module_lookup(c, cur_module(c), name);
    if (s) {
        ni->kind = NK_SYMBOL;
        ni->ref = s - 1;
        return val_of_symbol(c, s - 1, n);
    }

    u16 b = builtin_lookup(name, false);
    if (b) { Val v = v_rvalue(t->t_void, false); v.flags |= VF_BUILTIN; v.ref = b; return v; }

    ni->kind = NK_BUILTIN_VALUE;
    if ((str_eq(name, STR("lane_count")) || str_eq(name, STR("lane_id"))) && in_stage(c)) {
        error_at(c, n, DIAG_NOT_IN_STAGE, "'%.*s' is not available in a stage: its gang size is not fixed",
                 (int)name.len, name.ptr);
        return v_error(c);
    }
    static const struct { const char *name; u8 kind, bv; } stage_values[] = {
        { "vertex_id", FK_VERTEX, BV_VERTEX_ID }, { "instance_id", FK_VERTEX, BV_INSTANCE_ID },
        { "draw_id", FK_VERTEX, BV_DRAW_ID }, { "frag_coord", FK_FRAGMENT, BV_FRAG_COORD },
        { "front_facing", FK_FRAGMENT, BV_FRONT_FACING }, { "sample_id", FK_FRAGMENT, BV_SAMPLE_ID },
    };
    for (u32 i = 0; i < ARRAY_COUNT(stage_values); i++) {
        if (!str_eq(name, (Str){ stage_values[i].name, (i64)strlen(stage_values[i].name) })) continue;
        if (!c->fn || c->fn->kind != stage_values[i].kind) {
            error_at(c, n, DIAG_STAGE_ONLY, "'%.*s' is only available in a %s stage; pass it to the spmd fns that need it",
                     (int)name.len, name.ptr, stage_values[i].kind == FK_VERTEX ? "vertex" : "fragment");
            return v_error(c);
        }
        ni->ref = stage_values[i].bv;
        TypeId ty = stage_values[i].bv == BV_FRAG_COORD ? type_vector(t, t->t_f32, 4)
                  : stage_values[i].bv == BV_FRONT_FACING ? t->t_bool : t->t_u32;
        return v_rvalue(ty, true);
    }
    if (str_eq(name, STR("lane_count"))) {
        if (!spmd_only(c, n, "lane_count")) return v_error(c);
        ni->ref = BV_LANE_COUNT;
        return v_rvalue(t->t_u32, false);
    }
    if (str_eq(name, STR("lane_id"))) {
        if (!spmd_only(c, n, "lane_id")) return v_error(c);
        ni->ref = BV_LANE_ID;
        Val v = v_rvalue(t->t_u32, true);
        v.pattern = PAT_LINEAR;
        return v;
    }
    if (str_eq(name, STR("global_id")) || str_eq(name, STR("local_id"))) {
        bool global = str_eq(name, STR("global_id"));
        if (!kernel_only(c, n, global ? "global_id" : "local_id")) return v_error(c);
        ni->ref = global ? BV_GLOBAL_ID : BV_LOCAL_ID;
        Val v = v_rvalue(t->t_u32x3, true);
        if (c->fn->grid_dims == 1) v.pattern = PAT_LINEAR_X;
        return v;
    }
    if (str_eq(name, STR("group_id")) || str_eq(name, STR("group_count"))) {
        bool id = str_eq(name, STR("group_id"));
        if (!kernel_only(c, n, id ? "group_id" : "group_count")) return v_error(c);
        ni->ref = id ? BV_GROUP_ID : BV_GROUP_COUNT;
        return v_rvalue(t->t_u32x3, false);
    }
    if (str_eq(name, STR("subgroup_id"))) {
        if (!kernel_only(c, n, "subgroup_id")) return v_error(c);
        ni->ref = BV_SUBGROUP_ID;
        return v_rvalue(t->t_u32, false);
    }
    ni->kind = NK_NONE;

    TypeId bt = builtin_type_from_name(t, name);
    if (bt) { Val v = v_rvalue(bt, false); v.flags |= VF_TYPE; return v; }

    error_at(c, n, DIAG_UNKNOWN_NAME, "unknown name '%.*s'", (int)name.len, name.ptr);
    return v_error(c);
}

static i64 find_field(Symbol *s, Str name) {
    for (u32 i = 0; i < s->field_count; i++) if (str_eq(s->fields[i].name, name)) return i;
    return -1;
}

static int swizzle_index(char ch) {
    switch (ch) {
    case 'x': case 'r': return 0;
    case 'y': case 'g': return 1;
    case 'z': case 'b': return 2;
    case 'w': case 'a': return 3;
    default: return -1;
    }
}

// Edit distance, for "did you mean": small strings only.
static u32 name_distance(Str a, Str b) {
    if (a.len > 31 || b.len > 31) return 99;
    u32 row[32];
    for (u32 j = 0; j <= (u32)b.len; j++) row[j] = j;
    for (u32 i = 1; i <= (u32)a.len; i++) {
        u32 diag = row[0];
        row[0] = i;
        for (u32 j = 1; j <= (u32)b.len; j++) {
            u32 up = row[j];
            u32 best = diag + (a.ptr[i - 1] != b.ptr[j - 1]);
            if (up + 1 < best) best = up + 1;
            if (row[j - 1] + 1 < best) best = row[j - 1] + 1;
            row[j] = best;
            diag = up;
        }
    }
    return row[b.len];
}

// The value `name` of enum `type` (E.name, or .name where an E is expected).
static Val enum_member(Checker *c, TypeId type, Str name, u32 n) {
    Types *t = &c->types;
    char x[96];
    Symbol *s = c->syms[type_get(t, type)->decl];
    resolve_symbol(c, type_get(t, type)->decl);
    u32 best = 0, best_d = 3;
    for (u32 i = 0; i < s->value_count; i++) {
        if (str_eq(s->values[i].name, name)) {
            Val v = v_rvalue(type, false);
            v.flags |= VF_CONST;
            v.cv = (ConstVal){ .kind = CV_INT, .i = s->values[i].value };
            return v;
        }
        u32 d = name_distance(s->values[i].name, name);
        if (d < best_d && d * 3 <= (u32)name.len) { best_d = d; best = i + 1; }   // close for its length
    }
    if (best) {
        Str m = s->values[best - 1].name;
        error_at(c, n, DIAG_NO_ENUM_MEMBER, "%s has no member '%.*s'; did you mean '%.*s'?", TN(c, type, x),
                 (int)name.len, name.ptr, (int)m.len, m.ptr);
    } else {
        error_at(c, n, DIAG_NO_ENUM_MEMBER, "%s has no member '%.*s'", TN(c, type, x), (int)name.len, name.ptr);
    }
    return v_error(c);
}

// A variant of tagged union `type` named on its own (U.none, .none): only a
// variant that carries nothing is a value by itself.
static Val union_variant(Checker *c, TypeId type, Str name, u32 n) {
    Types *t = &c->types;
    char x[96];
    u32 decl = type_get(t, type)->decl;
    resolve_symbol(c, decl);
    Symbol *s = c->syms[decl];
    i64 f = find_field(s, name);
    if (f < 0) {
        error_at(c, n, DIAG_NO_ENUM_MEMBER, "%s has no variant '%.*s'", TN(c, type, x), (int)name.len, name.ptr);
        return v_error(c);
    }
    if (s->fields[f].type != t->t_void) {
        char y[96];
        error_at(c, n, DIAG_STRUCT_LIT_FIELDS, "variant '%.*s' carries a payload (%s): write %s{ %.*s = ... }", (int)name.len,
                 name.ptr, TN(c, s->fields[f].type, x), TN(c, type, y), (int)name.len, name.ptr);
        return v_error(c);
    }
    ninfo(c, n)->kind = NK_UNION_MAKE;
    ninfo(c, n)->ref = (u32)f;
    return v_rvalue(type, false);
}

// `.member`: an enum value whose enum is the type expected here.
static Val check_enum_lit(Checker *c, u32 n, TypeId want) {
    Types *t = &c->types;
    char x[96];
    Str name = node_str(c, n);
    if (want && ty_is_error(t, want)) return v_error(c);
    if (!want) {
        error_at(c, n, DIAG_CANNOT_INFER, "cannot infer the type of '.%.*s' here; write the type: E.%.*s",
                 (int)name.len, name.ptr, (int)name.len, name.ptr);
        return v_error(c);
    }
    if (type_kind(t, want) == TY_UNION) return union_variant(c, want, name, n);
    if (type_kind(t, want) != TY_ENUM) {
        error_at(c, n, DIAG_CANNOT_INFER, "'.%.*s' is an enum value, but %s is expected here", (int)name.len, name.ptr,
                 TN(c, want, x));
        return v_error(c);
    }
    return enum_member(c, want, name, n);
}

// A literal whose type comes from where it goes: `{ ... }` or `.member`.
static bool is_inferred_lit(Checker *c, u32 n) {
    Ast *ast = cur_ast(c);
    return n && (ast->kind[n] == N_ENUM_LIT || (ast->kind[n] == N_STRUCT_LIT && !ast->a[n]));
}

// Checks an expression whose value is not used because something around it is
// already wrong (a bad callee, a wrong argument count): no expected type is
// known, so a `{ ... }` or `.member` there is skipped rather than reported.
static void check_recover(Checker *c, u32 n) {
    if (!is_inferred_lit(c, n) && cur_ast(c)->kind[n] != N_FSTRING) check_expr(c, n, 0);
}

static Val check_field(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    Str name = node_str(c, n);
    char x[96];
    Val base = check_expr(c, ast->a[n], 0);
    if (v_err(c, base)) return base;

    if (base.flags & VF_MODULE) {
        Module *m = c->modules[base.ref];
        if (m->broken) return v_error(c);
        u32 s = module_lookup(c, m, name);
        if (!s) {
            error_at(c, n, DIAG_UNKNOWN_NAME, "module '%s' has no declaration named '%.*s'", m->display,
                     (int)name.len, name.ptr);
            return v_error(c);
        }
        Symbol *sym = c->syms[s - 1];
        ninfo(c, n)->kind = NK_SYMBOL;
        ninfo(c, n)->ref = s - 1;
        if (!sym->is_pub) {
            error_at(c, n, DIAG_NOT_PUBLIC, "'%.*s' is not public in module '%s'; mark it 'pub' to use it here",
                     (int)name.len, name.ptr, m->display);
        }
        return val_of_symbol(c, s - 1, n);
    }

    if (base.flags & VF_TYPE) {
        if (type_kind(t, base.type) == TY_ENUM) return enum_member(c, base.type, name, n);
        if (type_kind(t, base.type) == TY_UNION) {
            if (str_eq(name, STR("Tag"))) {   // U.Tag: the union's tag enum
                Val v = v_rvalue(c->syms[c->syms[type_get(t, base.type)->decl]->link_sym]->type, false);
                v.flags |= VF_TYPE;
                return v;
            }
            return union_variant(c, base.type, name, n);
        }
        error_at(c, n, DIAG_NO_FIELD, "type %s has no member '%.*s'", TN(c, base.type, x), (int)name.len, name.ptr);
        return v_error(c);
    }
    if (!v_is_value(c, base, ast->a[n])) return v_error(c);

    // One level of automatic dereference.
    TypeId bt = base.type;
    u16 lv = base.flags & (VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_CONST_MEM | VF_CONST_DATA);
    u32 root = base.local;
    if (type_kind(t, bt) == TY_PTR) {
        const Type pt = *type_get(t, bt);
        bt = pt.elem;
        lv = VF_LVALUE | VF_MEMORY | ((pt.flags & TF_CONST) ? VF_CONST_MEM : VF_MUTABLE);
        root = 0;
        ninfo(c, n)->deref = 1;
    }

    TypeKind k = type_kind(t, bt);
    if (k == TY_UNION) {
        error_at(c, n, DIAG_NO_FIELD, "a tagged union's payload is read with a switch: switch (u) { case .%.*s(x): "
                 "{ ... } }; tag_of(u) gives its tag", (int)name.len, name.ptr);
        return v_error(c);
    }
    if (k == TY_STRUCT || k == TY_RESOURCES || k == TY_PACKED) {
        Symbol *s = c->syms[type_get(t, bt)->decl];
        resolve_symbol(c, type_get(t, bt)->decl);
        i64 f = find_field(s, name);
        if (f < 0) {
            error_at(c, n, DIAG_NO_FIELD, "%s has no field '%.*s'", TN(c, bt, x), (int)name.len, name.ptr);
            return v_error(c);
        }
        ninfo(c, n)->kind = NK_FIELD;
        ninfo(c, n)->ref = (u32)f;
        Val v = v_rvalue(s->fields[f].type, base.varying);
        v.flags = lv;
        if (k == TY_PACKED) v.flags |= VF_BITFIELD;
        v.local = root;
        return v;
    }
    if (k == TY_VECTOR) {
        const Type vt = *type_get(t, bt);
        if (name.len < 1 || name.len > 4) goto bad_swizzle;
        bool dup = false;
        u32 seen = 0;
        for (i64 i = 0; i < name.len; i++) {
            int idx = swizzle_index(name.ptr[i]);
            if (idx < 0 || (u64)idx >= vt.count) goto bad_swizzle;
            if (seen & (1u << idx)) dup = true;
            seen |= 1u << idx;
        }
        ninfo(c, n)->kind = NK_SWIZZLE;
        Val v = v_rvalue(name.len == 1 ? vt.elem : type_vector(t, vt.elem, (u32)name.len), base.varying);
        v.flags = dup ? 0 : lv;
        v.local = root;
        if (base.pattern == PAT_LINEAR_X && name.len == 1 && swizzle_index(name.ptr[0]) == 0) v.pattern = PAT_LINEAR;
        return v;
    bad_swizzle:
        error_at(c, n, DIAG_NO_FIELD, "'%.*s' is not a valid swizzle of %s (use x y z w or r g b a)",
                 (int)name.len, name.ptr, TN(c, bt, x));
        return v_error(c);
    }
    if (k == TY_SLICE && str_eq(name, STR("ptr"))) {   // s.ptr: the slice's pointer (for C)
        ninfo(c, n)->kind = NK_SLICE_PTR;
        const Type st = *type_get(t, bt);
        return v_rvalue(type_ptr(t, st.elem, (st.flags & TF_CONST) != 0), base.varying);
    }
    if (k == TY_INT && str_eq(name, STR("bits"))) {
        ninfo(c, n)->kind = NK_BITS;
        Val v = base;
        v.type = bt;
        v.flags = (u16)(lv | VF_BITS);
        v.local = root;
        v.pattern = PAT_NONE;
        return v;
    }
    error_at(c, n, DIAG_NO_FIELD, "%s has no field '%.*s'", TN(c, bt, x), (int)name.len, name.ptr);
    return v_error(c);
}

// p.*: what a pointer points to, to read or to write.
static Val check_deref(Checker *c, u32 n) {
    Types *t = &c->types;
    u32 base_node = cur_ast(c)->a[n];
    char x[96];
    Val base = check_value(c, base_node, 0);
    if (v_err(c, base)) return base;
    TypeKind k = type_kind(t, base.type);
    if (k != TY_PTR) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "'.*' reads through a pointer, found %s%s", TN(c, base.type, x),
                 k == TY_SLICE ? "; index a slice: s[0]" : "");
        return v_error(c);
    }
    const Type pt = *type_get(t, base.type);
    if (type_kind(t, pt.elem) == TY_VOID) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "%s points to no type of its own; convert it first: ptr_cast(T, p).*",
                 TN(c, base.type, x));
        return v_error(c);
    }
    Val v = v_rvalue(pt.elem, base.varying);
    v.flags = VF_LVALUE | VF_MEMORY | ((pt.flags & TF_CONST) ? VF_CONST_MEM : VF_MUTABLE);
    return v;
}

// ---------------------------------------------------------------------------
// Indexing

static bool is_memory_base(Checker *c, Val base) {
    TypeKind k = type_kind(&c->types, base.type);
    return k == TY_SLICE || k == TY_PTR || (base.flags & VF_MEMORY);
}

static Val require_const_int(Checker *c, u32 n, const char *what) {
    Val v = comptime_value(c, check_value(c, n, 0));
    if (v_err(c, v)) return v;
    if (!(v.flags & VF_CONST) || v.cv.kind != CV_INT) {
        error_at(c, n, DIAG_BITS_NOT_CONST, "%s must be a compile-time constant", what);
        return v_error(c);
    }
    return v;
}

static Val check_index(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    Val base = check_expr(c, ast->a[n], 0);
    if (v_err(c, base)) return base;

    if (base.flags & VF_BITS) {
        Val idx = check_value(c, ast->b[n], 0);
        if (v_err(c, idx)) return idx;
        if (!ty_is_int_like(t, idx.type)) {
            error_at(c, ast->b[n], DIAG_TYPE_MISMATCH, "bit index must be an integer, found %s", TN(c, idx.type, x));
            return v_error(c);
        }
        u32 width = ty_bits(t, base.type);
        if ((idx.flags & VF_CONST) && (idx.cv.i < 0 || (u64)idx.cv.i >= width)) {
            error_at(c, ast->b[n], DIAG_OUT_OF_RANGE, "bit %lld is out of range for %s (bits 0..%u)",
                     (long long)idx.cv.i, TN(c, base.type, x), width - 1);
        }
        ninfo(c, n)->kind = NK_BITS_INDEX;
        Val v = v_rvalue(t->t_u1, base.varying || idx.varying);
        v.flags = (u16)((base.flags & (VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_CONST_MEM)) | VF_BITFIELD);
        v.local = base.local;
        if ((base.flags & VF_CONST) && (idx.flags & VF_CONST)) {
            v.cv = (ConstVal){ .kind = CV_INT, .i = (i64)(((u64)base.cv.i >> idx.cv.i) & 1) };
            v.flags |= VF_CONST;
        }
        return v;
    }

    if (!v_is_value(c, base, ast->a[n])) return v_error(c);
    TypeId bt = base.type;
    u16 lv = base.flags & (VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_CONST_MEM | VF_CONST_DATA);
    u32 root = base.local;
    if (type_kind(t, bt) == TY_PTR && type_kind(t, type_get(t, bt)->elem) == TY_ARRAY) {
        const Type pt = *type_get(t, bt);
        bt = pt.elem;
        lv = VF_LVALUE | VF_MEMORY | ((pt.flags & TF_CONST) ? VF_CONST_MEM : VF_MUTABLE);
        root = 0;
        ninfo(c, n)->deref = 1;
    }
    ninfo(c, n)->kind = NK_INDEX;
    const Type ty = *type_get(t, bt);
    TypeId elem;
    switch ((TypeKind)ty.kind) {
    case TY_ARRAY:  elem = ty.elem; break;
    case TY_VECTOR: elem = ty.elem; break;
    case TY_MATRIX: elem = type_vector(t, ty.elem, ty.bits); break;   // a column
    case TY_SLICE:
        elem = ty.elem;
        lv = VF_LVALUE | VF_MEMORY | ((ty.flags & TF_CONST) ? VF_CONST_MEM : VF_MUTABLE);
        root = 0;
        break;
    default:
        error_at(c, n, DIAG_TYPE_MISMATCH, "%s cannot be indexed", TN(c, bt, x));
        return v_error(c);
    }

    Val idx = check_value(c, ast->b[n], 0);
    if (v_err(c, idx)) return idx;
    if (!ty_is_int_like(t, idx.type)) {
        error_at(c, ast->b[n], DIAG_TYPE_MISMATCH, "index must be an integer, found %s", TN(c, idx.type, x));
        return v_error(c);
    }
    if ((ty.kind == TY_ARRAY || ty.kind == TY_VECTOR || ty.kind == TY_MATRIX) && (idx.flags & VF_CONST) &&
        (idx.cv.i < 0 || (u64)idx.cv.i >= ty.count)) {
        error_at(c, ast->b[n], DIAG_OUT_OF_RANGE, "index %lld is out of range for %s",
                 (long long)idx.cv.i, TN(c, bt, x));
    }
    Val probe = base;
    probe.type = bt;
    probe.flags = lv;
    bool atomic_address = false;
    for (u32 k = 0; k < c->atomic_index_count; k++) atomic_address |= c->atomic_index[k] == n;
    if (is_memory_base(c, probe) && !atomic_address &&
        ((idx.varying && idx.pattern != PAT_LINEAR) || (base.varying && ty.kind == TY_SLICE))) {
        error_at(c, n, DIAG_NEEDS_GATHER,
                 "indexing memory with an arbitrary varying index is a gather; write gather(a, i) to read "
                 "or scatter(a, i, v) to write (contiguous indices come from foreach or global_id.x)");
        Val g = v_rvalue(elem, true);
        g.flags = lv | VF_MUTABLE;   // reported once: an assignment through it is not a second error
        return g;
    }
    Val v = v_rvalue(elem, base.varying || idx.varying);
    v.flags = lv;
    v.local = root;
    return v;
}

static Val check_slice_expr(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 range = ast->b[n];
    Val base = check_expr(c, ast->a[n], 0);
    if (v_err(c, base)) return base;

    if (base.flags & VF_BITS) {
        if (!ast->a[range] || !ast->b[range]) {
            error_at(c, n, DIAG_BITS_NOT_CONST, "a bit range needs both bounds: x.bits[lo..hi]");
            return v_error(c);
        }
        Val lo = require_const_int(c, ast->a[range], "the low bound of a bit range");
        Val hi = require_const_int(c, ast->b[range], "the high bound of a bit range");
        if (v_err(c, lo) || v_err(c, hi)) return v_error(c);
        u32 width = ty_bits(t, base.type);
        if (lo.cv.i < 0 || hi.cv.i > (i64)width || lo.cv.i >= hi.cv.i) {
            error_at(c, range, DIAG_OUT_OF_RANGE, "bit range %lld..%lld is invalid for %s (bits 0..%u, lo < hi)",
                     (long long)lo.cv.i, (long long)hi.cv.i, TN(c, base.type, x), width);
            return v_error(c);
        }
        u32 w = (u32)(hi.cv.i - lo.cv.i);
        ninfo(c, n)->kind = NK_BITS_RANGE;
        Val v = v_rvalue(type_int(t, w, false), base.varying);
        v.flags = (u16)((base.flags & (VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_CONST_MEM)) | VF_BITFIELD);
        v.local = base.local;
        if (base.flags & VF_CONST) {
            u64 mask = w >= 64 ? ~0ull : ((1ull << w) - 1);
            v.cv = (ConstVal){ .kind = CV_INT, .i = (i64)(((u64)base.cv.i >> lo.cv.i) & mask) };
            v.flags |= VF_CONST;
        }
        return v;
    }

    if (!v_is_value(c, base, ast->a[n])) return v_error(c);
    ninfo(c, n)->kind = NK_SLICE;
    const Type ty = *type_get(t, base.type);
    TypeId result;
    if (ty.kind == TY_ARRAY) {
        if (!(base.flags & (VF_LVALUE | VF_CONST_DATA))) {
            error_at(c, n, DIAG_NOT_ASSIGNABLE, "only a named array can be sliced; name this one first (let a = ...;)");
            return v_error(c);
        }
        bool writable = (base.flags & VF_MUTABLE) != 0;
        result = type_slice(t, ty.elem, !writable);
    } else if (ty.kind == TY_SLICE) {
        result = base.type;
    } else {
        error_at(c, n, DIAG_TYPE_MISMATCH, "%s cannot be sliced", TN(c, base.type, x));
        return v_error(c);
    }
    bool varying = base.varying;
    for (u32 end = 0; end < 2; end++) {
        u32 e = end ? ast->b[range] : ast->a[range];
        if (!e) continue;
        Val b = check_value(c, e, 0);
        if (v_err(c, b)) continue;
        if (!ty_is_int_like(t, b.type)) error_at(c, e, DIAG_TYPE_MISMATCH, "slice bounds must be integers");
        varying |= b.varying;
    }
    return v_rvalue(result, varying);
}

static Val check_part_select(Checker *c, u32 n) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    Val base = check_expr(c, ast->a[n], 0);
    if (v_err(c, base)) return base;
    if (!(base.flags & VF_BITS)) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "'+:' selects bits; write x.bits[offset +: width]");
        return v_error(c);
    }
    Val off = check_value(c, ast->b[n], 0);
    Val w = require_const_int(c, ast->c[n], "the width of a bit selection");
    if (v_err(c, off) || v_err(c, w)) return v_error(c);
    if (!ty_is_int_like(t, off.type)) error_at(c, ast->b[n], DIAG_TYPE_MISMATCH, "bit offset must be an integer");
    u32 width = ty_bits(t, base.type);
    if (w.cv.i < 1 || w.cv.i > (i64)width) {
        error_at(c, ast->c[n], DIAG_OUT_OF_RANGE, "bit width %lld is invalid for %s (1..%u)", (long long)w.cv.i,
                 TN(c, base.type, x), width);
        return v_error(c);
    }
    ninfo(c, n)->kind = NK_BITS_PART;
    Val v = v_rvalue(type_int(t, (u32)w.cv.i, false), base.varying || off.varying);
    v.flags = (u16)((base.flags & (VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_CONST_MEM)) | VF_BITFIELD);
    v.local = base.local;
    return v;
}

// ---------------------------------------------------------------------------
// Literals of aggregates

// U{ variant = payload }: one variant and its payload.
static Val check_union_lit(Checker *c, u32 n, TypeId type, Symbol *s) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 inits = ast->b[n];
    u32 count = ast_list_count(ast, inits);
    if (ast->flags[n] & NF_REST) {
        error_at(c, n, DIAG_STRUCT_LIT_FIELDS, "a union literal names one variant; '..' has nothing to fill");
    }
    if (count != 1) {
        error_at(c, n, DIAG_STRUCT_LIT_FIELDS, "a %s literal names one variant and its payload: %s{ variant = value }%s",
                 TN(c, type, x), TN(c, type, x), count ? "" : ", or U.variant for one that carries nothing");
        for (u32 i = 0; i < count; i++) check_recover(c, ast->a[ast_list_items(ast, inits)[i]]);
        return v_error(c);
    }
    u32 fi = ast_list_items(ast, inits)[0];
    Str fname = node_str(c, fi);
    i64 f = find_field(s, fname);
    if (f < 0) {
        error_at(c, fi, DIAG_NO_ENUM_MEMBER, "%s has no variant '%.*s'", TN(c, type, x), (int)fname.len, fname.ptr);
        check_recover(c, ast->a[fi]);
        return v_error(c);
    }
    if (s->fields[f].type == t->t_void) {
        error_at(c, fi, DIAG_STRUCT_LIT_FIELDS, "variant '%.*s' carries nothing: write %s.%.*s", (int)fname.len,
                 fname.ptr, TN(c, type, x), (int)fname.len, fname.ptr);
        check_recover(c, ast->a[fi]);
        return v_error(c);
    }
    ninfo(c, fi)->kind = NK_FIELD_INIT;
    ninfo(c, fi)->ref = (u32)f;
    Val v = check_value(c, ast->a[fi], s->fields[f].type);
    v = coerce(c, v, s->fields[f].type, ast->a[fi]);
    if (v.varying) {
        error_at(c, n, DIAG_VARYING_TO_UNIFORM, "a tagged union cannot be varying yet: build it from uniform values");
    }
    ninfo(c, n)->kind = NK_UNION_MAKE;
    ninfo(c, n)->ref = (u32)f;
    return v_rvalue(type, false);
}

static Val check_struct_lit(Checker *c, u32 n, TypeId want) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    Val tv;
    TypeKind k;
    if (ast->a[n]) {
        tv = check_expr(c, ast->a[n], 0);
        if (v_err(c, tv)) return tv;
        k = type_kind(t, tv.type);
        if (!(tv.flags & VF_TYPE) || !(k == TY_STRUCT || k == TY_RESOURCES || k == TY_PACKED || k == TY_UNION)) {
            error_at(c, ast->a[n], DIAG_NOT_A_TYPE, "a struct literal needs a struct type before '{'");
            return v_error(c);
        }
    } else {
        // { ... }: the struct type expected here.
        if (want && ty_is_error(t, want)) return v_error(c);
        k = want ? type_kind(t, want) : TY_NONE;
        if (!(k == TY_STRUCT || k == TY_RESOURCES || k == TY_PACKED || k == TY_UNION)) {
            if (want) {
                error_at(c, n, DIAG_CANNOT_INFER, "'{ ... }' is a struct literal, but %s is expected here; "
                         "write the type: T{ ... }", TN(c, want, x));
            } else {
                error_at(c, n, DIAG_CANNOT_INFER, "cannot infer the type of '{ ... }' here; write the type: T{ ... }");
            }
            return v_error(c);
        }
        tv = v_rvalue(want, false);
    }
    u32 decl = type_get(t, tv.type)->decl;
    resolve_symbol(c, decl);
    Symbol *s = c->syms[decl];
    if (k == TY_UNION) return check_union_lit(c, n, tv.type, s);
    bool given[256] = {0};
    bool varying = false, all_const = false;
    u32 inits = ast->b[n];
    u32 count = ast_list_count(ast, inits);
    for (u32 i = 0; i < count; i++) {
        u32 fi = ast_list_items(ast, inits)[i];
        Str fname = node_str(c, fi);
        i64 f = find_field(s, fname);
        if (f < 0) {
            error_at(c, fi, DIAG_NO_FIELD, "%s has no field '%.*s'", TN(c, tv.type, x), (int)fname.len, fname.ptr);
            check_recover(c, ast->a[fi]);
            continue;
        }
        if (f < 256 && given[f]) {
            error_at(c, fi, DIAG_STRUCT_LIT_FIELDS, "field '%.*s' is given twice", (int)fname.len, fname.ptr);
        }
        if (f < 256) given[f] = true;
        ninfo(c, fi)->kind = NK_FIELD_INIT;
        ninfo(c, fi)->ref = (u32)f;
        Val v = check_value(c, ast->a[fi], s->fields[f].type);
        v = coerce(c, v, s->fields[f].type, ast->a[fi]);
        varying |= v.varying;
    }
    (void)all_const;
    char missing[256];
    StrBuf mb = { missing, sizeof missing, 0 };
    missing[0] = 0;
    u32 nmissing = 0;
    bool rest = (ast->flags[n] & NF_REST) != 0;
    for (u32 f = 0; f < s->field_count && f < 256; f++) {
        if (given[f] || rest || s->fields[f].has_def) continue;
        if (k == TY_PACKED && str_eq(s->fields[f].name, STR("_"))) continue;
        if (nmissing++) sb_puts(&mb, ", ");
        sb_put(&mb, s->fields[f].name.ptr, (size_t)s->fields[f].name.len);
    }
    if (nmissing) {
        error_at(c, n, DIAG_STRUCT_LIT_FIELDS, "%s literal is missing field%s: %s (give every field, or end with '..' for zeros)",
                 TN(c, tv.type, x), nmissing > 1 ? "s" : "", missing);
    }
    return v_rvalue(tv.type, varying);
}

static Val check_array_lit(Checker *c, u32 n, TypeId want) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 items = ast->a[n];
    u32 count = ast_list_count(ast, items);
    TypeKind wk = want ? type_kind(t, want) : TY_NONE;
    TypeId elem = (wk == TY_ARRAY || wk == TY_SLICE) ? type_get(t, want)->elem : 0;
    if (wk == TY_ARRAY && type_get(t, want)->count != count) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "expected %llu elements for %s, found %u",
                 (unsigned long long)type_get(t, want)->count, TN(c, want, x), count);
    }
    bool varying = false;
    for (u32 i = 0; i < count; i++) {
        u32 e = ast_list_items(ast, items)[i];
        Val v = check_value(c, e, elem);
        if (!elem) {
            v = default_type(c, v, e);
            elem = v.type;
        }
        v = coerce(c, v, elem, e);
        varying |= v.varying;
    }
    if (!elem) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "cannot infer the element type of an empty array literal");
        return v_error(c);
    }
    if (wk == TY_SLICE) {
        if (!(type_get(t, want)->flags & TF_CONST)) {
            error_at(c, n, DIAG_TYPE_MISMATCH, "an array literal is read-only; it converts to []const %s, not %s",
                     TN(c, elem, x), "a mutable slice");
        }
        return v_rvalue(want, varying);
    }
    return v_rvalue(type_array(t, elem, count), varying);
}

static Val check_tuple_lit(Checker *c, u32 n, TypeId want) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    u32 items = ast->a[n];
    u32 count = ast_list_count(ast, items);
    bool tuple_want = want && type_kind(t, want) == TY_TUPLE && type_tuple_count(t, want) == count;
    TypeId elems[32];
    bool varying = false;
    for (u32 i = 0; i < count && i < 32; i++) {
        u32 e = ast_list_items(ast, items)[i];
        TypeId w = tuple_want ? type_tuple_elem(t, want, i) : 0;
        Val v = check_value(c, e, w);
        v = w ? coerce(c, v, w, e) : default_type(c, v, e);
        elems[i] = v.type;
        varying |= v.varying;
    }
    return v_rvalue(type_tuple(t, elems, count < 32 ? count : 32), varying);
}

// ---------------------------------------------------------------------------
// Conversions written as calls: T(x), f32x3(a, b, c)

static Val convert_scalar(Checker *c, Val v, TypeId to, u32 n) {
    Types *t = &c->types;
    char a[96], b[96];
    if (v_err(c, v)) return v_error(c);
    TypeKind fk = type_kind(t, v.type), tk = type_kind(t, to);
    Val r = v_rvalue(to, v.varying);
    if (v.type == to) return v;
    if (tk == TY_INT && fk == TY_BOOL) {
        if (ty_bits(t, to) != 1) {
            error_at(c, n, DIAG_BAD_CONVERSION, "bool converts only to u1; write %s(u1(b))", TN(c, to, b));
        }
        if (v.flags & VF_CONST) { r.cv = (ConstVal){ .kind = CV_INT, .i = v.cv.i }; r.flags |= VF_CONST; }
        return r;
    }
    if ((tk == TY_INT || tk == TY_FLOAT) && (fk == TY_INT || fk == TY_FLOAT || fk == TY_UNTYPED_INT || fk == TY_UNTYPED_FLOAT)) {
        bool int_to_int = (fk == TY_INT || fk == TY_UNTYPED_INT) && tk == TY_INT;
        if (int_to_int || (fk == TY_UNTYPED_FLOAT && tk == TY_FLOAT)) {
            Val cv = coerce(c, v, to, n);   // lossless only: narrowing needs trunc/sat
            cv.pattern = v.pattern;
            return cv;
        }
        if (fk == TY_FLOAT && tk == TY_FLOAT) return r;   // rounds to nearest even
        return r;                                          // int <-> float
    }
    error_at(c, n, DIAG_BAD_CONVERSION, "cannot convert %s to %s with %s(x)%s", TN(c, v.type, a), TN(c, to, b), b,
             (fk == TY_ENUM || tk == TY_ENUM || fk == TY_PACKED || tk == TY_PACKED) ? "; use bitcast" : "");
    return v_error(c);
}

static Val check_conversion(Checker *c, TypeId to, u32 n, u32 args) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    u32 count = ast_list_count(ast, args);
    const u32 *items = ast_list_items(ast, args);
    TypeKind tk = type_kind(t, to);

    if (tk == TY_INT || tk == TY_FLOAT || tk == TY_BOOL) {
        if (count != 1) {
            error_at(c, n, DIAG_ARG_COUNT, "%s(x) takes one argument", TN(c, to, x));
            return v_error(c);
        }
        return convert_scalar(c, check_value(c, items[0], 0), to, items[0]);
    }
    if (tk == TY_VECTOR || tk == TY_MATRIX) {
        const Type vt = *type_get(t, to);
        u32 want_n = tk == TY_VECTOR ? (u32)vt.count : (u32)vt.count * vt.bits;
        TypeId col = tk == TY_MATRIX ? type_vector(t, vt.elem, vt.bits) : 0;
        u32 have = 0;
        bool varying = false;
        for (u32 i = 0; i < count; i++) {
            Val v = check_value(c, items[i], vt.elem);
            if (v_err(c, v)) { have = want_n; continue; }
            varying |= v.varying;
            TypeKind k = type_kind(t, v.type);
            if (tk == TY_MATRIX && v.type == col) { have += vt.bits; continue; }
            if (k == TY_VECTOR) {
                const Type st = *type_get(t, v.type);
                if (count == 1 && st.count == vt.count && tk == TY_VECTOR) {   // element-wise conversion
                    Val e = v_rvalue(st.elem, false);
                    convert_scalar(c, e, vt.elem, items[i]);
                    have = want_n;
                    continue;
                }
                if (st.elem != vt.elem) {
                    error_at(c, items[i], DIAG_TYPE_MISMATCH, "expected %s components, found %s",
                             TN(c, vt.elem, x), TN(c, v.type, x));
                }
                have += (u32)st.count;
                continue;
            }
            coerce(c, v, vt.elem, items[i]);
            have += 1;
        }
        if (count == 1 && have == 1) have = want_n;   // broadcast one scalar
        if (have != want_n) {
            error_at(c, n, DIAG_ARG_COUNT, "%s needs %u components, found %u", TN(c, to, x), want_n, have);
        }
        return v_rvalue(to, varying);
    }
    if (tk == TY_STRUCT || tk == TY_RESOURCES || tk == TY_PACKED) {
        error_at(c, n, DIAG_NOT_CALLABLE, "build a %s with a struct literal: %s{ field = value, ... }",
                 TN(c, to, x), x);
        return v_error(c);
    }
    error_at(c, n, DIAG_NOT_CALLABLE, "%s cannot be called or converted to", TN(c, to, x));
    return v_error(c);
}

// ---------------------------------------------------------------------------
// Calls

static Val check_user_call(Checker *c, u32 sym, u32 n, u32 args) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    resolve_symbol(c, sym);
    Symbol *s = c->syms[sym];
    u32 count = ast_list_count(ast, args);
    const u32 *items = ast_list_items(ast, args);

    if (s->fn_kind == FK_KERNEL) {
        error_at(c, n, DIAG_NOT_CALLABLE,
                 "kernel '%.*s' cannot be called directly; start it with cpu.dispatch or gpu.run",
                 (int)s->name.len, s->name.ptr);
        return v_error(c);
    }
    if (fk_stage(s->fn_kind)) {
        error_at(c, n, DIAG_NOT_CALLABLE, "stage '%.*s' cannot be called; it runs in a graphics pipeline (gpu.spirv, "
                 "gpu.create_graphics_pipeline)", (int)s->name.len, s->name.ptr);
        return v_error(c);
    }
    if (count != s->sig.param_count) {
        error_at(c, n, DIAG_ARG_COUNT, "'%.*s' takes %u argument%s, found %u", (int)s->name.len, s->name.ptr,
                 s->sig.param_count, s->sig.param_count == 1 ? "" : "s", count);
        for (u32 i = 0; i < count; i++) check_recover(c, items[i]);
        return v_error(c);
    }

    FnSig sig = s->sig;
    u32 inst = 0;
    if (s->is_generic) {
        inst = instantiate(c, sym, n, args);
        if (!inst) return v_error(c);
        sig = c->instances[inst - 1]->sig;
    }
    ninfo(c, n)->kind = NK_CALL_FN;
    ninfo(c, n)->ref = sym;
    ninfo(c, n)->ref2 = inst;

    bool caller_spmd = in_spmd(c);
    bool callee_spmd = s->fn_kind == FK_SPMD;
    bool reported_scalar_caller = false;
    for (u32 i = 0; i < count; i++) {
        Param *p = &sig.params[i];
        if (p->comptime) continue;
        if (p->fmt && ast->kind[items[i]] == N_FSTRING) {   // one call per piece (fstring.c)
            check_fstring(c, items[i]);
            continue;
        }
        Val v = check_value(c, items[i], p->type);
        v = coerce(c, v, p->type, items[i]);
        if (v_err(c, v)) continue;
        if (!callee_spmd && caller_spmd && v.varying) {
            error_at(c, items[i], DIAG_VARYING_TO_UNIFORM,
                     "'%.*s' is a scalar fn, so its arguments must be uniform; declare it 'spmd fn' to call it per lane",
                     (int)s->name.len, s->name.ptr);
        } else if (callee_spmd && !p->varying && v.varying) {
            error_at(c, items[i], DIAG_VARYING_TO_UNIFORM,
                     "parameter '%.*s' of '%.*s' is uniform, but this argument is varying",
                     (int)p->name.len, p->name.ptr, (int)s->name.len, s->name.ptr);
        }
        if (callee_spmd && !caller_spmd && p->varying && !reported_scalar_caller) {
            reported_scalar_caller = true;
            error_at(c, n, DIAG_SPMD_FROM_SCALAR,
                     "'%.*s' has varying parameters, so only SPMD code can call it; from fn code, start a kernel "
                     "with cpu.dispatch", (int)s->name.len, s->name.ptr);
        }
    }
    record_call(c, sym);
    (void)x;
    if (callee_spmd && !caller_spmd && sig.ret && sig.ret_varying && !reported_scalar_caller) {
        error_at(c, n, DIAG_SPMD_FROM_SCALAR,
                 "'%.*s' returns a varying value, which fn code cannot hold; reduce it inside the spmd fn and "
                 "return a uniform value", (int)s->name.len, s->name.ptr);
    }
    if (!sig.ret) return v_rvalue(t->t_void, false);
    return v_rvalue(sig.ret, callee_spmd ? sig.ret_varying : false);
}

static Val check_builtin(Checker *c, u16 b, u32 n, u32 args, TypeId want, u32 decl_sym);

// A function named where a function type is expected: its value. A Lane fn
// becomes a fn(...) value; an extern "C" fn (imported, or a Lane callback with
// a body) an extern "C" fn(...) one. The signatures must be the same.
static Val fn_value(Checker *c, Val v, TypeId want, u32 n) {
    Types *t = &c->types;
    char x[96], y[96];
    Symbol *s = c->syms[v.ref];
    resolve_symbol(c, v.ref);
    const Type wt = *type_get(t, want);
    bool want_c = (wt.flags & TF_CABI) != 0;
    if (s->kind != SYM_FN || s->fn_kind != FK_FN || s->is_generic || s->builtin) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "only a fn (not an spmd fn, kernel, stage, generic or builtin function) "
                 "can be a function value");
        return v_error(c);
    }
    bool is_c = s->is_extern || s->c_abi;
    if (want_c && !is_c) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "'%.*s' uses Lane's convention; a C function pointer needs a function "
                 "declared extern \"C\" fn %.*s(...) { ... }", (int)s->name.len, s->name.ptr, (int)s->name.len, s->name.ptr);
        return v_error(c);
    }
    if (!want_c && s->is_extern) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "'%.*s' is a C function: its value is an extern \"C\" fn(...)",
                 (int)s->name.len, s->name.ptr);
        return v_error(c);
    }
    TypeId ps[32];
    for (u32 i = 0; i < s->sig.param_count && i < 32; i++) ps[i] = s->sig.params[i].type;
    TypeId ret = s->sig.ret && s->sig.ret != t->t_void ? s->sig.ret : 0;
    TypeId have = type_fnptr(t, ps, s->sig.param_count < 32 ? s->sig.param_count : 32, ret, want_c);
    if (have != want) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "'%.*s' is %s, but %s is expected", (int)s->name.len, s->name.ptr,
                 TN(c, have, x), TN(c, want, y));
        return v_error(c);
    }
    if (want_c && s->c_abi && !c->sym_c_callback) {   // the runtime makes the C entry (lane_c_callback)
        u32 cb = new_symbol(c, s->module, s->unit, SYM_FN, STR("lane_c_callback"), 0, 0);
        c->syms[cb]->is_extern = 1;
        c->syms[cb]->state = RES_DONE;
        c->sym_c_callback = cb + 1;
    }
    if (!s->is_extern) record_call(c, v.ref);
    Val r = v_rvalue(want, false);
    r.node = n;
    return r;
}

// A call through a function value (fn code only: SPMD code calls only what it can see).
static Val check_ptr_call(Checker *c, u32 n, Val f, u32 args) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    u32 count = ast_list_count(ast, args);
    const u32 *items = ast_list_items(ast, args);
    const Type ft = *type_get(t, f.type);
    u32 np = t->extra[ft.count];
    if (in_spmd(c)) {
        error_at(c, n, DIAG_VARYING_OUTSIDE, "function values are called from fn code; SPMD code calls functions by name");
        for (u32 i = 0; i < count; i++) check_recover(c, items[i]);
        return v_error(c);
    }
    if (count != np) {
        error_at(c, n, DIAG_ARG_COUNT, "this function value takes %u argument%s, found %u", np, np == 1 ? "" : "s", count);
        for (u32 i = 0; i < count; i++) check_recover(c, items[i]);
        return v_error(c);
    }
    for (u32 i = 0; i < count; i++) {
        TypeId pt = t->extra[ft.count + 1 + i];
        Val v = check_value(c, items[i], pt);
        coerce(c, v, pt, items[i]);
    }
    ninfo(c, n)->kind = NK_CALL_PTR;
    return v_rvalue(ft.elem ? ft.elem : t->t_void, false);
}

static Val check_call(Checker *c, u32 n, TypeId want) {
    Ast *ast = cur_ast(c);
    u32 callee = ast->a[n];
    u32 args = ast->b[n];
    Val f;
    if (ast->kind[callee] == N_IDENT) {
        // Calls look up functions before builtins, so a module may define its own `max`.
        f = check_ident(c, callee);
    } else {
        f = check_expr(c, callee, 0);
    }
    if (v_err(c, f)) {
        u32 count = ast_list_count(ast, args);
        for (u32 i = 0; i < count; i++) check_recover(c, ast_list_items(ast, args)[i]);
        return f;
    }
    if (f.flags & VF_BUILTIN) {
        if (builtin_info[f.ref].flags & BF_SPMD && !spmd_only(c, callee, builtin_info[f.ref].name)) return v_error(c);
        if (builtin_info[f.ref].flags & BF_KERNEL && !kernel_only(c, callee, builtin_info[f.ref].name)) return v_error(c);
        if (builtin_info[f.ref].flags & BF_CROSS && in_stage(c)) {
            error_at(c, callee, DIAG_NOT_IN_STAGE, "'%s' works across the gang, and a stage's gang size is not fixed",
                     builtin_info[f.ref].name);
            return v_error(c);
        }
        if (builtin_info[f.ref].flags & BF_FRAGMENT && c->fn && c->fn->kind != FK_SPMD && c->fn->kind != FK_FRAGMENT) {
            error_at(c, callee, DIAG_STAGE_ONLY, "'%s' needs a fragment's neighbors: it is only available in fragment "
                     "stages and the spmd fns they call", builtin_info[f.ref].name);
            return v_error(c);
        }
        ninfo(c, n)->kind = NK_CALL_BUILTIN;
        ninfo(c, n)->ref = f.ref;
        ninfo(c, n)->ref2 = 0;
        return check_builtin(c, (u16)f.ref, n, args, want, 0);
    }
    if (f.flags & VF_TYPE) {
        ninfo(c, n)->kind = NK_CALL_CONVERT;
        return check_conversion(c, f.type, n, args);
    }
    if (f.flags & VF_FN) {
        Symbol *s = c->syms[f.ref];
        if (s->builtin) {
            if (builtin_traces(s->builtin) && !spmd_only(c, callee, builtin_info[s->builtin].name)) return v_error(c);
            ninfo(c, n)->kind = NK_CALL_BUILTIN;
            ninfo(c, n)->ref = s->builtin;
            ninfo(c, n)->ref2 = f.ref;
            return check_builtin(c, s->builtin, n, args, want, f.ref);
        }
        return check_user_call(c, f.ref, n, args);
    }
    if (type_kind(&c->types, f.type) == TY_FNPTR && !(f.flags & (VF_TYPE | VF_MODULE))) {
        NodeInfo *ci = ninfo(c, callee);   // (check_ident does not record what check_expr would)
        ci->type = ci->final = f.type;
        ci->flags = f.flags;
        ci->varying = f.varying;
        return check_ptr_call(c, n, f, args);
    }
    error_at(c, callee, DIAG_NOT_CALLABLE, "this is not a function, so it cannot be called");
    return v_error(c);
}

// ---------------------------------------------------------------------------
// Builtins

static bool arg_count(Checker *c, u32 n, u32 count, u32 lo, u32 hi, const char *name) {
    if (count >= lo && count <= hi) return true;
    if (lo == hi) error_at(c, n, DIAG_ARG_COUNT, "%s takes %u argument%s, found %u", name, lo, lo == 1 ? "" : "s", count);
    else error_at(c, n, DIAG_ARG_COUNT, "%s takes %u to %u arguments, found %u", name, lo, hi, count);
    return false;
}

static Val type_arg(Checker *c, u32 n) {
    Val v = check_expr(c, n, 0);
    if (v_err(c, v)) return v;
    if (!(v.flags & VF_TYPE)) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "expected a type here");
        return v_error(c);
    }
    return v;
}

static Val numeric_arg(Checker *c, u32 n, bool want_float, const char *name) {
    char x[96];
    Val v = check_value(c, n, 0);
    if (v_err(c, v)) return v;
    bool ok = want_float ? ty_is_float_like(&c->types, v.type) : ty_is_numeric(&c->types, v.type);
    if (!ok) {
        error_at(c, n, DIAG_TYPE_MISMATCH, "%s needs %s, found %s", name, want_float ? "floats" : "numbers",
                 TN(c, v.type, x));
        return v_error(c);
    }
    return v;
}

static Val kernel_args(Checker *c, u32 n, const u32 *items, u32 count, u32 kernel_index, const char *name) {
    Types *t = &c->types;
    if (count <= kernel_index) {
        error_at(c, n, DIAG_ARG_COUNT, "%s needs a kernel argument", name);
        return v_error(c);
    }
    Val k = check_expr(c, items[kernel_index], 0);
    if (v_err(c, k)) return k;
    if (!(k.flags & VF_FN) || c->syms[k.ref]->fn_kind != FK_KERNEL) {
        error_at(c, items[kernel_index], DIAG_TYPE_MISMATCH, "%s expects a kernel here", name);
        return v_error(c);
    }
    Symbol *ks = c->syms[k.ref];
    resolve_symbol(c, k.ref);
    u32 rest = count - kernel_index - 1;
    if (rest != ks->sig.param_count) {
        error_at(c, n, DIAG_ARG_COUNT, "kernel '%.*s' takes %u argument%s, found %u", (int)ks->name.len,
                 ks->name.ptr, ks->sig.param_count, ks->sig.param_count == 1 ? "" : "s", rest);
        return v_rvalue(t->t_void, false);
    }
    for (u32 i = 0; i < rest; i++) {
        u32 a = items[kernel_index + 1 + i];
        Val v = check_value(c, a, ks->sig.params[i].type);
        v = coerce(c, v, ks->sig.params[i].type, a);
        require_uniform(c, v, a, "a kernel argument");
    }
    record_call(c, k.ref);
    return v_rvalue(t->t_void, false);
}

static TypeId std_type(Checker *c, u32 decl_sym, const char *name) {
    if (!decl_sym) return c->types.t_error;
    Module *m = c->modules[c->syms[decl_sym]->module];
    u32 s = module_lookup(c, m, (Str){ name, (i64)strlen(name) });
    if (!s || c->syms[s - 1]->kind != SYM_TYPE) return c->types.t_error;
    return c->syms[s - 1]->type;
}

static Val check_builtin(Checker *c, u16 b, u32 n, u32 args, TypeId want, u32 decl_sym) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96], y[96];
    u32 count = ast_list_count(ast, args);
    const u32 *a = ast_list_items(ast, args);
    const char *name = builtin_info[b].name;
    (void)want;

    if (b >= B_META_KIND && b <= B_META_FROM_NAME) return check_meta(c, b, n, args, decl_sym);
    if (b >= B_CPU_ATOMIC_LOAD && b <= B_CPU_SPAWN) return check_cpu(c, b, n, args, decl_sym);
    if (b >= B_ATOMIC_ADD && b <= B_ATOMIC_CAS) return check_atomic(c, b, n, args);
    switch (b) {
    case B_LEN: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        if (v_err(c, v)) return v;
        TypeId ty = v.type;
        if (type_kind(t, ty) == TY_PTR) ty = type_get(t, ty)->elem;
        TypeKind k = type_kind(t, ty);
        if (k != TY_ARRAY && k != TY_SLICE) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "len needs an array or slice, found %s", TN(c, v.type, x));
            return v_error(c);
        }
        Val r = v_rvalue(t->t_u64, v.varying);
        if (k == TY_ARRAY) { r.flags |= VF_CONST; r.cv = (ConstVal){ .kind = CV_INT, .i = (i64)type_get(t, ty)->count }; }
        return r;
    }
    case B_SELECT: {
        if (!arg_count(c, n, count, 3, 3, name)) return v_error(c);
        Val m = check_value(c, a[0], 0);
        Val p = check_value(c, a[1], want);
        Val q = check_value(c, a[2], want);
        if (v_err(c, m) || v_err(c, p) || v_err(c, q)) return v_error(c);
        if (!ty_is_bool_like(t, m.type)) {
            error_at(c, a[0], DIAG_CONDITION_NOT_BOOL, "select's first argument must be a bool mask, found %s", TN(c, m.type, x));
            return v_error(c);
        }
        TypeId ty = unify(c, &p, &q, n, false);
        if (ty_is_error(t, ty)) return v_error(c);
        if (ty_is_untyped(t, ty)) { p = default_type(c, p, a[1]); ty = p.type; }
        if (type_kind(t, m.type) == TY_VECTOR) {
            if (type_kind(t, ty) != TY_VECTOR || type_get(t, ty)->count != type_get(t, m.type)->count) {
                error_at(c, a[0], DIAG_TYPE_MISMATCH, "a %s mask selects between vectors of the same length, found %s",
                         TN(c, m.type, x), TN(c, ty, y));
            }
        }
        return v_rvalue(ty, m.varying || p.varying || q.varying);
    }
    case B_ANY: case B_ALL: case B_NONE: case B_BALLOT: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], t->t_bool);
        coerce(c, v, t->t_bool, a[0]);
        return v_rvalue(b == B_BALLOT ? t->t_u64 : t->t_bool, false);
    }
    case B_REDUCE_ADD: case B_REDUCE_MIN: case B_REDUCE_MAX: case B_PREFIX_ADD: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = numeric_arg(c, a[0], false, name);
        if (v_err(c, v)) return v;
        v = default_type(c, v, a[0]);
        return v_rvalue(v.type, b == B_PREFIX_ADD);
    }
    case B_REDUCE_AND: case B_REDUCE_OR: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        if (v_err(c, v)) return v;
        if (!ty_is_int_like(t, v.type) && !ty_is_bool_like(t, v.type)) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s needs integers or bools, found %s", name, TN(c, v.type, x));
        }
        return v_rvalue(default_type(c, v, a[0]).type, false);
    }
    case B_BROADCAST_FIRST: case B_EXTRACT: case B_SHUFFLE: case B_ROTATE: {
        u32 need = b == B_BROADCAST_FIRST ? 1 : 2;
        if (!arg_count(c, n, count, need, need, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        if (v_err(c, v)) return v;
        v = default_type(c, v, a[0]);
        if (need == 2) {
            Val i = check_value(c, a[1], t->t_u32);
            if (!v_err(c, i) && !ty_is_int_like(t, i.type)) error_at(c, a[1], DIAG_TYPE_MISMATCH, "%s needs an integer lane index", name);
            if (b == B_EXTRACT || b == B_ROTATE) require_uniform(c, i, a[1], b == B_EXTRACT ? "the lane index" : "the rotate amount");
        }
        return v_rvalue(v.type, b == B_SHUFFLE || b == B_ROTATE);
    }
    case B_ACTIVE_COUNT: case B_FIRST_ACTIVE:
        if (!arg_count(c, n, count, 0, 0, name)) return v_error(c);
        return v_rvalue(t->t_u32, false);
    case B_GATHER: case B_SCATTER: {
        u32 need = b == B_GATHER ? 2 : 3;
        if (!arg_count(c, n, count, need, need, name)) return v_error(c);
        Val m = check_value(c, a[0], 0);
        Val i = check_value(c, a[1], 0);
        if (v_err(c, m) || v_err(c, i)) return v_error(c);
        TypeKind k = type_kind(t, m.type);
        if (k != TY_SLICE && k != TY_ARRAY) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s needs a slice or array, found %s", name, TN(c, m.type, x));
            return v_error(c);
        }
        if (!ty_is_int_like(t, i.type)) error_at(c, a[1], DIAG_TYPE_MISMATCH, "%s needs an integer index", name);
        TypeId elem = type_get(t, m.type)->elem;
        if (b == B_SCATTER) {
            if (k == TY_SLICE && (type_get(t, m.type)->flags & TF_CONST)) {
                error_at(c, a[0], DIAG_CONST_MEMORY, "scatter writes through a read-only slice %s", TN(c, m.type, x));
            }
            Val v = check_value(c, a[2], elem);
            coerce(c, v, elem, a[2]);
            return v_rvalue(t->t_void, false);
        }
        return v_rvalue(elem, true);
    }
    case B_POPCOUNT: case B_CLZ: case B_CTZ: case B_BIT_REVERSE: case B_BYTE_SWAP: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        if (v_err(c, v)) return v;
        if (!ty_is_int(t, v.type)) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s needs a sized integer, found %s", name, TN(c, v.type, x));
            return v_error(c);
        }
        bool counts = b == B_POPCOUNT || b == B_CLZ || b == B_CTZ;
        return v_rvalue(counts ? t->t_u32 : v.type, v.varying);
    }
    case B_ROTL: case B_ROTR: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        Val s = check_value(c, a[1], t->t_u32);
        if (v_err(c, v) || v_err(c, s)) return v_error(c);
        if (!ty_is_int(t, v.type) || !ty_is_int_like(t, s.type)) {
            error_at(c, n, DIAG_TYPE_MISMATCH, "%s needs a sized integer and a shift amount", name);
            return v_error(c);
        }
        return v_rvalue(v.type, v.varying || s.varying);
    }
    case B_FMA: case B_MIN: case B_MAX: case B_CLAMP: case B_POW: case B_ATAN2: case B_DOT: case B_CROSS: {
        u32 need = (b == B_FMA || b == B_CLAMP) ? 3 : 2;
        if (!arg_count(c, n, count, need, need, name)) return v_error(c);
        bool floats = b == B_FMA || b == B_POW || b == B_ATAN2 || b == B_DOT || b == B_CROSS;
        Val v[3];
        bool varying = false;
        for (u32 i = 0; i < need; i++) {
            v[i] = numeric_arg(c, a[i], floats, name);
            if (v_err(c, v[i])) return v_error(c);
            varying |= v[i].varying;
        }
        TypeId ty = unify(c, &v[0], &v[1], n, false);
        if (need == 3 && !ty_is_error(t, ty)) {
            Val acc = v_rvalue(ty, false);
            acc.cv = v[0].cv;
            ty = unify(c, &acc, &v[2], n, false);
        }
        if (ty_is_error(t, ty)) return v_error(c);
        if (ty_is_untyped(t, ty)) ty = default_type(c, v_rvalue(ty, false), n).type;
        if (b == B_DOT || b == B_CROSS) {
            if (type_kind(t, ty) != TY_VECTOR || (b == B_CROSS && type_get(t, ty)->count != 3)) {
                error_at(c, n, DIAG_TYPE_MISMATCH, "%s needs %s, found %s", name,
                         b == B_CROSS ? "3-component float vectors" : "float vectors", TN(c, ty, x));
                return v_error(c);
            }
            return v_rvalue(b == B_DOT ? type_get(t, ty)->elem : ty, varying);
        }
        return v_rvalue(ty, varying);
    }
    case B_ABS: case B_SQRT: case B_FLOOR: case B_CEIL: case B_ROUND: case B_SIN: case B_COS: case B_TAN: case B_EXP:
    case B_LOG: case B_FRACT: case B_LENGTH: case B_NORMALIZE: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = numeric_arg(c, a[0], b != B_ABS, name);
        if (v_err(c, v)) return v;
        v = default_type(c, v, a[0]);
        if (b == B_LENGTH) {
            if (type_kind(t, v.type) != TY_VECTOR) {
                error_at(c, a[0], DIAG_TYPE_MISMATCH, "length needs a float vector, found %s", TN(c, v.type, x));
                return v_error(c);
            }
            return v_rvalue(type_get(t, v.type)->elem, v.varying);
        }
        return v_rvalue(v.type, v.varying);
    }
    case B_TRUNC: case B_SAT: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val to = type_arg(c, a[0]);
        Val v = check_value(c, a[1], 0);
        if (v_err(c, to) || v_err(c, v)) return v_error(c);
        if (!ty_is_int(t, to.type)) {
            error_at(c, a[0], DIAG_BAD_CONVERSION, "%s converts to an integer type, not %s", name, TN(c, to.type, x));
            return v_error(c);
        }
        if (!ty_is_int_like(t, v.type)) {
            error_at(c, a[1], DIAG_BAD_CONVERSION, "%s needs an integer; for floats use %s(x), which saturates",
                     name, TN(c, to.type, x));
            return v_error(c);
        }
        if (ty_is_int(t, v.type) && b == B_TRUNC && ty_bits(t, to.type) > ty_bits(t, v.type)) {
            error_at(c, n, DIAG_BAD_CONVERSION, "trunc to the wider %s does nothing; widening is implicit",
                     TN(c, to.type, x));
        }
        Val r = v_rvalue(to.type, v.varying);
        if ((v.flags & VF_CONST) && v.cv.kind == CV_INT) {
            u32 bits = ty_bits(t, to.type);
            bool sg = ty_is_signed(t, to.type);
            if (b == B_TRUNC) {
                r.cv = (ConstVal){ .kind = CV_INT, .i = const_wrap(v.cv.i, bits, sg) };
            } else {
                i64 lo = sg ? (bits >= 64 ? INT64_MIN : -(i64)(1ull << (bits - 1))) : 0;
                i64 hi = sg ? (bits >= 64 ? INT64_MAX : (i64)(1ull << (bits - 1)) - 1)
                            : (bits >= 63 ? INT64_MAX : (i64)((1ull << bits) - 1));
                r.cv = (ConstVal){ .kind = CV_INT, .i = v.cv.i < lo ? lo : v.cv.i > hi ? hi : v.cv.i };
            }
            r.flags |= VF_CONST;
        }
        return r;
    }
    case B_BITCAST: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val to = type_arg(c, a[0]);
        Val v = check_value(c, a[1], 0);
        if (v_err(c, to) || v_err(c, v)) return v_error(c);
        if (ty_is_untyped(t, v.type)) {
            error_at(c, a[1], DIAG_BITCAST_WIDTH, "bitcast needs a sized value; give the literal a type, e.g. u32(5)");
            return v_error(c);
        }
        u32 from_w = type_bit_width(c, v.type), to_w = type_bit_width(c, to.type);
        if (!from_w || !to_w || from_w != to_w) {
            error_at(c, n, DIAG_BITCAST_WIDTH, "bitcast needs equal widths: %s is %u bits, %s is %u bits",
                     TN(c, v.type, x), from_w, TN(c, to.type, y), to_w);
            return v_error(c);
        }
        Val r = v_rvalue(to.type, v.varying);
        if ((v.flags & VF_CONST) && v.cv.kind == CV_INT && ty_is_int(t, to.type)) {
            r.cv = (ConstVal){ .kind = CV_INT, .i = const_wrap(v.cv.i, to_w, ty_is_signed(t, to.type)) };
            r.flags |= VF_CONST;
        }
        return r;
    }
    case B_CONCAT: {
        if (count < 2) { arg_count(c, n, count, 2, 64, name); return v_error(c); }
        u32 total = 0;
        bool varying = false;
        for (u32 i = 0; i < count; i++) {
            Val v = check_value(c, a[i], 0);
            if (v_err(c, v)) return v_error(c);
            if (!ty_is_int(t, v.type) || ty_is_signed(t, v.type)) {
                error_at(c, a[i], DIAG_TYPE_MISMATCH,
                         "concat takes unsigned sized integers, found %s%s", TN(c, v.type, x),
                         ty_is_untyped(t, v.type) ? " (give literals a width, e.g. u1(0))" : "");
                return v_error(c);
            }
            total += ty_bits(t, v.type);
            varying |= v.varying;
        }
        if (total > 64) {
            error_at(c, n, DIAG_CONCAT_WIDTH, "concat result would be %u bits; the limit is 64", total);
            return v_error(c);
        }
        return v_rvalue(type_int(t, total, false), varying);
    }
    case B_SLICE: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val p = check_value(c, a[0], 0);
        Val len = check_value(c, a[1], t->t_u64);
        if (v_err(c, p) || v_err(c, len)) return v_error(c);
        if (type_kind(t, p.type) != TY_PTR) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "slice(p, n) needs a pointer, found %s", TN(c, p.type, x));
            return v_error(c);
        }
        coerce(c, len, t->t_u64, a[1]);
        const Type pt = *type_get(t, p.type);
        return v_rvalue(type_slice(t, pt.elem, (pt.flags & TF_CONST) != 0), p.varying || len.varying);
    }
    case B_PTR_CAST: {
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val to = type_arg(c, a[0]);
        Val p = check_value(c, a[1], 0);
        if (v_err(c, to) || v_err(c, p)) return v_error(c);
        if (type_kind(t, p.type) != TY_PTR) {
            error_at(c, a[1], DIAG_TYPE_MISMATCH, "ptr_cast needs a pointer, found %s", TN(c, p.type, x));
            return v_error(c);
        }
        return v_rvalue(type_ptr(t, to.type, (type_get(t, p.type)->flags & TF_CONST) != 0), p.varying);
    }
    case B_SIZE_OF: case B_ALIGN_OF: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val to = type_arg(c, a[0]);
        if (v_err(c, to)) return v_error(c);
        u64 size, align;
        type_layout(c, to.type, &size, &align);
        Val r = v_rvalue(t->t_u64, false);
        r.flags |= VF_CONST;
        r.cv = (ConstVal){ .kind = CV_INT, .i = (i64)(b == B_SIZE_OF ? size : align) };
        return r;
    }
    case B_OFFSET_OF: {
        // offset_of(T, field): the field's byte offset in T, a compile-time u64.
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val to = type_arg(c, a[0]);
        if (v_err(c, to)) return v_error(c);
        TypeKind k = type_kind(t, to.type);
        if (k != TY_STRUCT && k != TY_RESOURCES) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "offset_of needs a struct type, found %s%s", TN(c, to.type, x),
                     k == TY_PACKED ? " (a packed struct's fields are bits, not bytes)" : "");
            return v_error(c);
        }
        if (ast->kind[a[1]] != N_IDENT) {
            error_at(c, a[1], DIAG_TYPE_MISMATCH, "offset_of takes the field's name: offset_of(%s, field)",
                     TN(c, to.type, x));
            return v_error(c);
        }
        type_size(c, to.type);   // computes the field offsets
        Symbol *ss = c->syms[type_get(t, to.type)->decl];
        Str fname = node_str(c, a[1]);
        for (u32 i = 0; i < ss->field_count; i++) {
            if (!str_eq(ss->fields[i].name, fname)) continue;
            Val r = v_rvalue(t->t_u64, false);
            r.flags |= VF_CONST;
            r.cv = (ConstVal){ .kind = CV_INT, .i = (i64)ss->fields[i].offset };
            return r;
        }
        error_at(c, a[1], DIAG_NO_FIELD, "%s has no field '%.*s'", TN(c, to.type, x), (int)fname.len, fname.ptr);
        return v_error(c);
    }
    case B_TAG_OF: {
        // tag_of(u): a tagged union's tag, a value of its enum U.Tag (u may be a pointer to one).
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], 0);
        if (v_err(c, v)) return v;
        TypeId ut = v.type;
        if (type_kind(t, ut) == TY_PTR) ut = type_get(t, ut)->elem;
        if (type_kind(t, ut) != TY_UNION) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "tag_of needs a tagged union (or a pointer to one), found %s",
                     TN(c, v.type, x));
            return v_error(c);
        }
        if (v.varying) {
            error_at(c, a[0], DIAG_VARYING_TO_UNIFORM, "a tagged union cannot be varying yet");
            return v_error(c);
        }
        resolve_symbol(c, type_get(t, ut)->decl);
        return v_rvalue(c->syms[c->syms[type_get(t, ut)->decl]->link_sym]->type, false);
    }
    case B_EXPECT: case B_STATIC_ASSERT: {
        if (!arg_count(c, n, count, 1, b == B_EXPECT ? 1 : 2, name)) return v_error(c);
        Val v = check_value(c, a[0], t->t_bool);
        v = coerce(c, v, t->t_bool, a[0]);
        if (b == B_STATIC_ASSERT) v = comptime_value(c, v);
        if (b == B_STATIC_ASSERT && !v_err(c, v)) {
            if (!(v.flags & VF_CONST)) error_at(c, a[0], DIAG_NOT_CONST, "static_assert needs a compile-time condition");
            else if (!v.cv.i) {
                Str msg = count == 2 ? node_str(c, a[1]) : STR("\"condition is false\"");
                error_at(c, n, DIAG_STATIC_ASSERT, "static assertion failed: %.*s", (int)msg.len, msg.ptr);
            }
            if (count == 2) check_value(c, a[1], t->t_string);
        }
        return v_rvalue(t->t_void, false);
    }
    case B_GROUP_BARRIER:
        if (!arg_count(c, n, count, 0, 0, name)) return v_error(c);
        return v_rvalue(t->t_void, false);
    case B_DDX: case B_DDY: case B_FWIDTH: {
        // The difference to the neighbor in the 2x2 quad (fwidth: |ddx| + |ddy|).
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val v = check_value(c, a[0], want);
        if (v_err(c, v)) return v_error(c);
        if (ty_is_untyped(t, v.type)) v = default_type(c, v, a[0]);
        if (!ty_is_float_like(t, v.type) || type_kind(t, v.type) == TY_MATRIX || ty_bits(t, ty_scalar(t, v.type)) != 32) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s takes f32 or a vector of f32, found %s", name, TN(c, v.type, x));
            return v_error(c);
        }
        return v_rvalue(v.type, true);
    }
    case B_SAMPLE_LOD: case B_SAMPLE: case B_LOAD: case B_STORE: {
        u32 need = b == B_SAMPLE_LOD ? 4 : b == B_SAMPLE ? 3 : b == B_LOAD ? 2 : 3;
        if (!arg_count(c, n, count, need, need, name)) return v_error(c);
        Val tex = check_value(c, a[0], 0);
        if (v_err(c, tex)) return v_error(c);
        if (type_kind(t, tex.type) != TY_TEXTURE) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s needs a texture, found %s", name, TN(c, tex.type, x));
            return v_error(c);
        }
        const Type tt = *type_get(t, tex.type);
        u32 dims = tt.bits == TEX_CUBE ? 3 : tt.bits;
        bool varying = tex.varying;
        if (b == B_SAMPLE_LOD || b == B_SAMPLE) {
            if (tt.flags & TF_RW) coerce(c, tex, type_texture(t, tt.bits, false, tt.elem), a[0]);   // rwtex -> tex
            if (type_kind(t, ty_scalar(t, tt.elem)) != TY_FLOAT) {
                error_at(c, a[0], DIAG_TYPE_MISMATCH, "only float textures can be sampled (filtering mixes texels); use load for %s",
                         TN(c, tex.type, x));
            }
            Val s = check_value(c, a[1], 0);
            if (!v_err(c, s) && s.type != t->t_sampler) error_at(c, a[1], DIAG_TYPE_MISMATCH, "expected a sampler");
            TypeId coord = dims == 1 ? t->t_f32 : type_vector(t, t->t_f32, dims);
            Val uv = check_value(c, a[2], coord);
            coerce(c, uv, coord, a[2]);
            varying |= uv.varying || s.varying;
            if (b == B_SAMPLE) return v_rvalue(tt.elem, true);    // the level comes from the quad: per lane
            Val lod = check_value(c, a[3], t->t_f32);
            coerce(c, lod, t->t_f32, a[3]);
            varying |= lod.varying;
            return v_rvalue(tt.elem, varying);
        }
        if (b == B_STORE && !(tt.flags & TF_RW)) {
            error_at(c, a[0], DIAG_CONST_MEMORY, "store needs a writable texture (rwtex), found %s", TN(c, tex.type, x));
        }
        Val p = check_value(c, a[1], dims == 1 ? t->t_u32 : 0);
        if (!v_err(c, p) && ty_is_untyped(t, p.type)) p = coerce(c, p, t->t_u32, a[1]);
        if (!v_err(c, p)) {
            TypeId sc = ty_scalar(t, p.type);
            u32 pn = type_kind(t, p.type) == TY_VECTOR ? (u32)type_get(t, p.type)->count : 1;
            if (!ty_is_int(t, sc) || pn != dims) {
                error_at(c, a[1], DIAG_TYPE_MISMATCH, "texel coordinates for %s are %u integer component%s, found %s",
                         TN(c, tex.type, x), dims, dims == 1 ? "" : "s", TN(c, p.type, y));
            }
            varying |= p.varying;
        }
        if (b == B_STORE) {
            Val v = check_value(c, a[2], tt.elem);
            coerce(c, v, tt.elem, a[2]);
            return v_rvalue(t->t_void, false);
        }
        return v_rvalue(tt.elem, varying);
    }
    case B_SAMPLE_CMP: case B_SAMPLE_CMP_LOD: case B_GATHER4: case B_GATHER4_CMP: {
        // sample_cmp(tex, smp, uv, ref) and sample_cmp_lod(tex, smp, uv, ref, lod): depth comparison
        // (shadow) sampling with a compare sampler, f32 in 0..1. gather4(tex, smp, uv, component) and
        // gather4_cmp(tex, smp, uv, ref): the four texels bilinear filtering would read at uv
        // (one component of each, or each one's comparison), in the order (-,+) (+,+) (+,-) (-,-).
        bool gather = b == B_GATHER4 || b == B_GATHER4_CMP, cmp = b != B_GATHER4;
        u32 need = b == B_SAMPLE_CMP_LOD ? 5 : 4;
        if (!arg_count(c, n, count, need, need, name)) return v_error(c);
        Val tex = check_value(c, a[0], 0);
        if (v_err(c, tex)) return v_error(c);
        if (type_kind(t, tex.type) != TY_TEXTURE) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s needs a texture, found %s", name, TN(c, tex.type, x));
            return v_error(c);
        }
        const Type tt = *type_get(t, tex.type);
        u32 dims = tt.bits == TEX_CUBE ? 3 : tt.bits;
        if (tt.flags & TF_RW) coerce(c, tex, type_texture(t, tt.bits, false, tt.elem), a[0]);   // rwtex -> tex
        TypeId es = ty_scalar(t, tt.elem);
        u32 comps = type_kind(t, tt.elem) == TY_VECTOR ? (u32)type_get(t, tt.elem)->count : 1;
        if (cmp && tt.elem != t->t_f32) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s compares depths: it needs a texture of f32, found %s", name,
                     TN(c, tex.type, x));
        } else if (gather && tt.bits != TEX_2D && tt.bits != TEX_CUBE) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s reads a 2x2 footprint: it needs a tex2d or texcube, found %s", name,
                     TN(c, tex.type, x));
        } else if (cmp && tt.bits == TEX_3D) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s cannot compare in a 3-D texture", name);
        }
        Val s = check_value(c, a[1], 0);
        if (!v_err(c, s) && s.type != t->t_sampler) error_at(c, a[1], DIAG_TYPE_MISMATCH, "expected a sampler");
        TypeId coord = dims == 1 ? t->t_f32 : type_vector(t, t->t_f32, dims);
        Val uv = check_value(c, a[2], coord);
        coerce(c, uv, coord, a[2]);
        bool varying = tex.varying || s.varying || uv.varying;
        if (b == B_GATHER4) {
            Val k = check_value(c, a[3], t->t_u32);
            if (v_err(c, k)) return v_error(c);
            k = coerce(c, k, t->t_u32, a[3]);
            if (!(k.flags & VF_CONST)) {
                error_at(c, a[3], DIAG_NOT_CONST, "gather4's component must be a compile-time constant");
            } else if (k.cv.i < 0 || (u64)k.cv.i >= comps) {
                error_at(c, a[3], DIAG_OUT_OF_RANGE, "component %lld is out of range for %s (0..%u)", (long long)k.cv.i,
                         TN(c, tex.type, x), comps - 1);
            }
            return v_rvalue(type_vector(t, es, 4), varying);
        }
        Val ref = check_value(c, a[3], t->t_f32);
        coerce(c, ref, t->t_f32, a[3]);
        varying |= ref.varying;
        if (b == B_SAMPLE_CMP) return v_rvalue(t->t_f32, true);   // the level comes from the quad: per lane
        if (b == B_SAMPLE_CMP_LOD) {
            Val lod = check_value(c, a[4], t->t_f32);
            coerce(c, lod, t->t_f32, a[4]);
            varying |= lod.varying;
            return v_rvalue(t->t_f32, varying);
        }
        return v_rvalue(type_vector(t, t->t_f32, 4), varying);
    }
    case B_CPU_DISPATCH: case B_GPU_RUN: {
        // cpu.dispatch(pool, kernel, count, args...)   gpu.run(frame, kernel, groups, args...)
        if (count < 3) { arg_count(c, n, count, 3, 64, name); return v_error(c); }
        check_value(c, a[0], 0);
        // cpu.dispatch counts grid points in each of the kernel's dimensions:
        // u32 for grid(1), u32x2 for grid(2), u32x3 for grid(3).
        TypeId size_type = t->t_u32x3;
        if (b == B_CPU_DISPATCH) {
            Val kv = check_expr(c, a[1], 0);
            u32 dims = 1;
            if ((kv.flags & VF_FN) && c->syms[kv.ref]->fn_kind == FK_KERNEL) {
                resolve_symbol(c, kv.ref);
                dims = c->syms[kv.ref]->grid_dims ? c->syms[kv.ref]->grid_dims : 1;
            }
            size_type = dims == 1 ? t->t_u32 : type_vector(t, t->t_u32, dims);
        }
        Val size = check_value(c, a[2], size_type);
        if (!v_err(c, size)) coerce(c, size, size_type, a[2]);
        u32 reordered[64];
        u32 m = 0;
        reordered[m++] = a[1];
        for (u32 i = 3; i < count && m < 64; i++) reordered[m++] = a[i];
        return kernel_args(c, n, reordered, m, 0, name);
    }
    case B_GPU_SPIRV: case B_GPU_KERNEL_INFO: case B_GPU_PUSH_CONSTANTS: {
        // gpu.spirv(kernel), gpu.kernel_info(kernel), gpu.push_constants(kernel, args...)
        if (count < 1 || (b != B_GPU_PUSH_CONSTANTS && count != 1)) {
            arg_count(c, n, count, 1, b == B_GPU_PUSH_CONSTANTS ? 64 : 1, name);
            return v_error(c);
        }
        Val k = check_expr(c, a[0], 0);
        if (v_err(c, k)) return v_error(c);
        bool entry = (k.flags & VF_FN) && fk_entry(c->syms[k.ref]->fn_kind);
        if (!entry || (b == B_GPU_KERNEL_INFO && c->syms[k.ref]->fn_kind != FK_KERNEL)) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, b == B_GPU_KERNEL_INFO ? "%s takes a kernel (gpu.stage_info takes a stage)"
                     : "%s takes a kernel or a stage", name);
            return v_error(c);
        }
        Symbol *ks = c->syms[k.ref];
        resolve_symbol(c, k.ref);
        if (b == B_GPU_SPIRV) return v_rvalue(type_slice(t, t->t_u32, true), false);
        if (b == B_GPU_KERNEL_INFO) return v_rvalue(std_type(c, decl_sym, "KernelInfo"), false);
        // A fragment stage's last parameter is its inputs, not a push constant.
        u32 pushed = ks->sig.param_count - (ks->fn_kind == FK_FRAGMENT && ks->sig.param_count ? 1 : 0);
        if (count - 1 != pushed) {
            error_at(c, n, DIAG_ARG_COUNT, "'%.*s' takes %u push-constant argument%s, found %u", (int)ks->name.len, ks->name.ptr,
                     pushed, pushed == 1 ? "" : "s", count - 1);
            return v_error(c);
        }
        TypeId buffer = std_type(c, decl_sym, "Buffer");
        u64 off = 0;
        bool bad = false;
        for (u32 i = 0; i < pushed; i++) {
            Param *p = &ks->sig.params[i];
            u64 size, align;
            type_layout(c, p->type, &size, &align);
            off = ((off + align - 1) & ~(align - 1)) + size;
            TypeKind pk = type_kind(t, p->type);
            if (pk == TY_SLICE || pk == TY_PTR) {
                Val v = check_value(c, a[i + 1], buffer);
                if (v_err(c, v)) { bad = true; continue; }
                if (v.type != buffer) {
                    error_at(c, a[i + 1], DIAG_TYPE_MISMATCH, "parameter '%.*s' is GPU memory (%s): pass a gpu.Buffer, "
                             "found %s", (int)p->name.len, p->name.ptr, TN(c, p->type, x), TN(c, v.type, y));
                    bad = true;
                }
            } else if (type_has_pointers(c, p->type)) {
                error_at(c, a[i + 1], DIAG_TYPE_MISMATCH, "parameter '%.*s' (%s) holds slices or pointers, which do not "
                         "cross from the CPU; make GPU memory a parameter of its own", (int)p->name.len, p->name.ptr,
                         TN(c, p->type, x));
                bad = true;
            } else {
                Val v = check_value(c, a[i + 1], p->type);
                v = coerce(c, v, p->type, a[i + 1]);
                bad |= v_err(c, v);
            }
        }
        if (bad) return v_error(c);
        return v_rvalue(type_array(t, t->t_u8, (off + 3) & ~3ull), false);   // Vulkan pushes multiples of 4 bytes
    }
    case B_GPU_STAGE_INFO: {
        // gpu.stage_info(stage): its entry point and push-constant size.
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val k = check_expr(c, a[0], 0);
        if (v_err(c, k)) return v_error(c);
        if (!(k.flags & VF_FN) || !fk_stage(c->syms[k.ref]->fn_kind)) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s takes a vertex or fragment stage", name);
            return v_error(c);
        }
        resolve_symbol(c, k.ref);
        return v_rvalue(std_type(c, decl_sym, "StageInfo"), false);
    }
    case B_GPU_CHECK_PIPELINE: {
        // gpu.check_pipeline(vs, fs): the two link. Checked here; nothing runs.
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val vs = check_expr(c, a[0], 0), fs = check_expr(c, a[1], 0);
        if (v_err(c, vs) || v_err(c, fs)) return v_error(c);
        if (!(vs.flags & VF_FN) || c->syms[vs.ref]->fn_kind != FK_VERTEX) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s takes a vertex stage first", name);
            return v_error(c);
        }
        if (!(fs.flags & VF_FN) || c->syms[fs.ref]->fn_kind != FK_FRAGMENT) {
            error_at(c, a[1], DIAG_TYPE_MISMATCH, "%s takes a fragment stage second", name);
            return v_error(c);
        }
        resolve_symbol(c, vs.ref);
        resolve_symbol(c, fs.ref);
        Symbol *v = c->syms[vs.ref], *f = c->syms[fs.ref];
        if (!f->sig.param_count) return v_rvalue(t->t_void, false);   // reported at the stage
        if (v->sig.ret != f->sig.params[f->sig.param_count - 1].type) {
            error_at(c, n, DIAG_STAGE_INTERFACE, "'%.*s' outputs %s, but '%.*s' takes %s", (int)v->name.len, v->name.ptr,
                     TN(c, v->sig.ret, x), (int)f->name.len, f->name.ptr,
                     TN(c, f->sig.params[f->sig.param_count - 1].type, y));
        }
        bool same = v->sig.param_count == f->sig.param_count - 1;
        for (u32 i = 0; same && i < v->sig.param_count; i++) same = v->sig.params[i].type == f->sig.params[i].type;
        if (!same) {
            error_at(c, n, DIAG_STAGE_INTERFACE, "'%.*s' and '%.*s' share one push-constant block, so they take the same "
                     "parameters (the fragment stage's inputs come after them)", (int)v->name.len, v->name.ptr,
                     (int)f->name.len, f->name.ptr);
        }
        return v_rvalue(t->t_void, false);
    }
    case B_GPU_COMPUTE_PASS: {
        // gpu.compute_pass(graph, "name", kernel, accesses...)
        if (count < 3) { arg_count(c, n, count, 3, 64, name); return v_error(c); }
        check_value(c, a[0], 0);
        Val nm = check_value(c, a[1], t->t_string);
        coerce(c, nm, t->t_string, a[1]);
        Val k = check_expr(c, a[2], 0);
        if (!v_err(c, k) && (!(k.flags & VF_FN) || c->syms[k.ref]->fn_kind != FK_KERNEL)) {
            error_at(c, a[2], DIAG_TYPE_MISMATCH, "%s expects a kernel here", name);
        }
        TypeId access = std_type(c, decl_sym, "Access");
        for (u32 i = 3; i < count; i++) {
            Val v = check_value(c, a[i], access);
            coerce(c, v, access, a[i]);
        }
        return v_rvalue(t->t_void, false);
    }
    case B_GPU_TEXTURE1D: case B_GPU_TEXTURE2D: case B_GPU_TEXTURE3D: {
        // gpu.texture2d(f32x4, width, height): a new texture, zeroed.
        u32 dims = b == B_GPU_TEXTURE1D ? 1 : b == B_GPU_TEXTURE2D ? 2 : 3;
        if (!arg_count(c, n, count, dims + 1, dims + 1, name)) return v_error(c);
        Val tv = type_arg(c, a[0]);
        if (v_err(c, tv)) return v_error(c);
        for (u32 i = 1; i <= dims; i++) {
            Val s = check_value(c, a[i], t->t_u32);
            coerce(c, s, t->t_u32, a[i]);
        }
        TypeId e = tv.type;
        TypeId es = ty_scalar(t, e);
        u32 comps = type_kind(t, e) == TY_VECTOR ? (u32)type_get(t, e)->count : 1;
        if (!((type_kind(t, es) == TY_FLOAT || type_kind(t, es) == TY_INT) && ty_bits(t, es) == 32 &&
              type_kind(t, e) != TY_MATRIX && (comps == 1 || comps == 2 || comps == 4))) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "texels are f32, u32 or i32, with 1, 2 or 4 components, found %s",
                     TN(c, e, x));
            return v_error(c);
        }
        return v_rvalue(type_texture(t, dims == 1 ? TEX_1D : dims == 2 ? TEX_2D : TEX_3D, true, e), false);
    }
    case B_GPU_SAMPLER: {
        // gpu.sampler(gpu.Filter.linear, gpu.Wrap.clamp), and a compare sampler for sample_cmp and
        // gather4_cmp: gpu.sampler(.linear, .clamp, gpu.Compare.greater_equal)
        if (!arg_count(c, n, count, 2, 3, name)) return v_error(c);
        TypeId filter = std_type(c, decl_sym, "Filter"), wrap = std_type(c, decl_sym, "Wrap");
        Val f = check_value(c, a[0], filter);
        coerce(c, f, filter, a[0]);
        Val w = check_value(c, a[1], wrap);
        coerce(c, w, wrap, a[1]);
        if (count == 3) {
            TypeId cmp = std_type(c, decl_sym, "Compare");
            Val o = check_value(c, a[2], cmp);
            coerce(c, o, cmp, a[2]);
        }
        return v_rvalue(t->t_sampler, false);
    }
    case B_GPU_RAY_QUERY: {
        // gpu.ray_query(scene, ray): each lane starts a trace.
        if (!arg_count(c, n, count, 2, 2, name)) return v_error(c);
        Val s = check_value(c, a[0], t->t_accel);
        if (!v_err(c, s) && s.type != t->t_accel) {
            error_at(c, a[0], DIAG_TYPE_MISMATCH, "%s traces through an accel (gpu.scene), found %s", name, TN(c, s.type, x));
        } else if (s.varying) {
            error_at(c, a[0], DIAG_VARYING_TO_UNIFORM, "%s: every lane traces through the same scene, so it must be uniform", name);
        }
        TypeId ray = std_type(c, decl_sym, "Ray");
        Val r = check_value(c, a[1], ray);
        coerce(c, r, ray, a[1]);
        return v_rvalue(t->t_ray_query, true);
    }
    case B_GPU_PROCEED: case B_GPU_CANDIDATE: case B_GPU_ACCEPT: case B_GPU_STOP: case B_GPU_COMMITTED: {
        if (!arg_count(c, n, count, 1, 1, name)) return v_error(c);
        Val q = check_expr(c, a[0], 0);
        if (v_err(c, q)) return v_error(c);
        if (q.type != t->t_ray_query || ast->kind[a[0]] != N_IDENT) {
            error_at(c, a[0], DIAG_RAY_QUERY, "%s takes the name of a ray query: let q = gpu.ray_query(scene, ray);", name);
            return v_error(c);
        }
        if (b == B_GPU_PROCEED) return v_rvalue(t->t_bool, true);
        if (b == B_GPU_ACCEPT || b == B_GPU_STOP) return v_rvalue(t->t_void, false);
        return v_rvalue(std_type(c, decl_sym, "Hit"), true);
    }
    case B_GPU_READS: case B_GPU_WRITES: {
        for (u32 i = 0; i < count; i++) {
            Val v = check_value(c, a[i], 0);
            if (v_err(c, v)) continue;
            TypeKind k = type_kind(t, v.type);
            if (k != TY_SLICE && k != TY_PTR && k != TY_TEXTURE) {
                error_at(c, a[i], DIAG_TYPE_MISMATCH, "%s takes buffers (slices or pointers) and textures, found %s",
                         name, TN(c, v.type, x));
            }
        }
        return v_rvalue(std_type(c, decl_sym, "Access"), false);
    }
    default:
        error_at(c, n, DIAG_NOT_CALLABLE, "builtin '%s' is not implemented yet", name);
        return v_error(c);
    }
}

// ---------------------------------------------------------------------------
// Expressions

static Val check_expr_inner(Checker *c, u32 n, TypeId want) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    switch ((NodeKind)ast->kind[n]) {
    case N_ERROR:
        return v_error(c);
    case N_IDENT:
        return check_ident(c, n);
    case N_INT: {
        bool overflow;
        Val v = v_rvalue(t->t_untyped_int, false);
        v.cv = parse_int_literal(c, n, &overflow);
        v.flags |= VF_CONST;
        if (overflow) {
            error_at(c, n, DIAG_DOES_NOT_FIT, "integer literal does not fit in 64 bits");
            return v_error(c);
        }
        return v;
    }
    case N_FLOAT:
        return v_rvalue(t->t_untyped_float, false);
    case N_STRING:
        return v_rvalue(t->t_string, false);
    case N_FSTRING:
        error_at(c, n, DIAG_FSTRING_PLACE, "an f-string is not a value: pass it to a parameter marked @fmt, like "
                 "io.print(f\"...\"), str.append(&b, f\"...\") or fmt.buf(out, f\"...\")");
        return v_error(c);
    case N_BOOL: {
        Val v = v_rvalue(t->t_bool, false);
        v.flags |= VF_CONST;
        v.cv = (ConstVal){ .kind = CV_BOOL, .i = node_str(c, n).ptr[0] == 't' };
        return v;
    }
    case N_UNDEFINED: {
        if (!want) {
            error_at(c, n, DIAG_UNDEFINED_VALUE, "'undefined' needs a declared type: var x: T = undefined;");
            return v_error(c);
        }
        Val v = v_rvalue(want, false);
        v.flags |= VF_UNDEF;
        return v;
    }
    case N_NULL_LIT: {
        if (!want || (type_kind(t, want) != TY_PTR && type_kind(t, want) != TY_FNPTR)) {
            if (want && !ty_is_error(t, want)) {
                error_at(c, n, DIAG_TYPE_MISMATCH, "'null' is a pointer; expected %s", TN(c, want, x));
            } else if (!want) {
                error_at(c, n, DIAG_TYPE_MISMATCH, "'null' needs a pointer type: give the variable one (let p: *T = null;)");
            }
            return v_error(c);
        }
        return v_rvalue(want, false);
    }
    case N_BINARY: {
        TokenKind op = (TokenKind)cur_unit(c)->toks.kind[ast->token[n]];
        bool arith = op != TOK_EQ_EQ && op != TOK_NOT_EQ && op != TOK_LT && op != TOK_LT_EQ && op != TOK_GT &&
                     op != TOK_GT_EQ && op != TOK_AND_AND && op != TOK_OR_OR;
        if ((op == TOK_EQ_EQ || op == TOK_NOT_EQ) && ast->kind[ast->a[n]] == N_NULL_LIT) {   // null == p
            Val b = check_value(c, ast->b[n], 0);
            Val a = check_value(c, ast->a[n], v_err(c, b) ? 0 : b.type);
            return check_binary_vals(c, op, a, b, n, want);
        }
        if ((op == TOK_EQ_EQ || op == TOK_NOT_EQ) && ast->kind[ast->b[n]] == N_NULL_LIT) {   // p == null
            Val a = check_value(c, ast->a[n], 0);
            Val b = check_value(c, ast->b[n], v_err(c, a) ? 0 : a.type);
            return check_binary_vals(c, op, a, b, n, want);
        }
        if (!arith && is_inferred_lit(c, ast->b[n]) && !is_inferred_lit(c, ast->a[n])) {   // x == .member
            Val a = check_value(c, ast->a[n], 0);
            Val b = check_value(c, ast->b[n], v_err(c, a) ? 0 : a.type);
            if (v_err(c, a)) return a;
            return check_binary_vals(c, op, a, b, n, want);
        }
        if (!arith && is_inferred_lit(c, ast->a[n]) && !is_inferred_lit(c, ast->b[n])) {   // .member == x
            Val b = check_value(c, ast->b[n], 0);
            Val a = check_value(c, ast->a[n], v_err(c, b) ? 0 : b.type);
            if (v_err(c, b)) return b;
            return check_binary_vals(c, op, a, b, n, want);
        }
        Val a = check_value(c, ast->a[n], arith ? want : 0);
        Val b = check_value(c, ast->b[n], arith && op != TOK_LSHIFT && op != TOK_RSHIFT ? want : 0);
        return check_binary_vals(c, op, a, b, n, want);
    }
    case N_UNARY: {
        TokenKind op = (TokenKind)cur_unit(c)->toks.kind[ast->token[n]];
        if (op == TOK_AMP) {
            Val v = check_expr(c, ast->a[n], 0);
            if (v_err(c, v)) return v;
            if (!(v.flags & VF_LVALUE) || (v.flags & (VF_BITS | VF_BITFIELD))) {
                error_at(c, n, DIAG_NOT_ASSIGNABLE, "'&' needs a variable or memory location");
                return v_error(c);
            }
            Val r = v_rvalue(type_ptr(t, v.type, !(v.flags & VF_MUTABLE)), v.varying);
            return r;
        }
        Val v = check_value(c, ast->a[n], want);
        if (v_err(c, v)) return v;
        Val r = v;
        r.flags &= (u16)~(VF_LVALUE | VF_MUTABLE | VF_MEMORY | VF_BITS | VF_CONST_MEM);
        r.local = 0;
        r.pattern = PAT_NONE;
        if (op == TOK_MINUS) {
            if (!ty_is_numeric(t, v.type)) {
                error_at(c, n, DIAG_BAD_OPERATOR, "unary '-' needs a number, found %s", TN(c, v.type, x));
                return v_error(c);
            }
            if ((v.flags & VF_CONST) && v.cv.kind == CV_INT) {
                r.cv.i = ty_is_untyped(t, v.type) ? -v.cv.i
                       : const_wrap(-v.cv.i, ty_bits(t, v.type), ty_is_signed(t, v.type));
                r.cv.big = false;
            }
        } else if (op == TOK_BANG) {
            if (!ty_is_bool_like(t, v.type)) {
                error_at(c, n, DIAG_BAD_OPERATOR, "'!' needs a bool, found %s", TN(c, v.type, x));
                return v_error(c);
            }
            if (v.flags & VF_CONST) r.cv.i = !v.cv.i;
        } else if (op == TOK_TILDE) {
            if (!ty_is_int_like(t, v.type)) {
                error_at(c, n, DIAG_BAD_OPERATOR, "'~' needs an integer, found %s", TN(c, v.type, x));
                return v_error(c);
            }
            if (ty_is_untyped(t, v.type)) r = default_type(c, r, n);
            if ((r.flags & VF_CONST) && r.cv.kind == CV_INT) {
                r.cv.i = const_wrap(~r.cv.i, ty_bits(t, r.type), ty_is_signed(t, r.type));
            }
        }
        return r;
    }
    case N_CALL:        return check_call(c, n, want);
    case N_INDEX:       return check_index(c, n);
    case N_SLICE:       return check_slice_expr(c, n);
    case N_PART_SELECT: return check_part_select(c, n);
    case N_FIELD:       return check_field(c, n);
    case N_DEREF:       return check_deref(c, n);
    case N_STRUCT_LIT:  return check_struct_lit(c, n, want);
    case N_ENUM_LIT:    return check_enum_lit(c, n, want);
    case N_ARRAY_LIT:   return check_array_lit(c, n, want);
    case N_TUPLE_LIT:   return check_tuple_lit(c, n, want);
    case N_TYPE_GENERIC: case N_TYPE_SLICE: case N_TYPE_ARRAY: case N_TYPE_PTR: case N_TYPE_FN: {   // a type argument
        if (ast->kind[n] == N_TYPE_PTR && ast->kind[ast->a[n]] == N_IDENT) {   // C's *p
            Str name = node_str(c, ast->a[n]);
            i64 li = find_local(c, name);
            if (li >= 0 && c->locals[li].kind != LK_TYPE) {
                error_at(c, n, DIAG_TYPE_MISMATCH, "'*%.*s' would be a pointer type; what a pointer points to is '%.*s.*'",
                         (int)name.len, name.ptr, (int)name.len, name.ptr);
                return v_error(c);
            }
        }
        Val v = v_rvalue(resolve_type(c, n), false);
        if (v_err(c, v)) return v;
        v.flags |= VF_TYPE;
        return v;
    }
    case N_RANGE:
        error_at(c, n, DIAG_TYPE_MISMATCH, "a range can only appear in a loop header or an index");
        return v_error(c);
    default:
        error_at(c, n, DIAG_TYPE_MISMATCH, "expected an expression");
        return v_error(c);
    }
}

static Val check_expr(Checker *c, u32 n, TypeId want) {
    if (!n) return v_error(c);
    Val v = check_expr_inner(c, n, want);
    v.node = n;
    NodeInfo *ni = ninfo(c, n);
    ni->type = ni->final = v.type;
    ni->flags = v.flags;
    ni->varying = v.varying;
    ni->pattern = v.pattern;
    ni->cv = (v.flags & VF_CONST) ? v.cv.i : 0;
    if (v.flags & VF_MODULE) ni->ref = v.ref;
    return v;
}

// ---------------------------------------------------------------------------
// Types written in source

static TypeId resolve_type_q(Checker *c, u32 n, u8 *qual) {
    Types *t = &c->types;
    Ast *ast = cur_ast(c);
    char x[96];
    if (qual) *qual = 0;
    switch ((NodeKind)ast->kind[n]) {
    case N_TYPE_QUAL: {
        if (!qual) {
            error_at(c, n, DIAG_NESTED_QUALIFIER, "'%.*s' applies only to a whole parameter, return or variable type",
                     (int)node_str(c, n).len, node_str(c, n).ptr);
            return resolve_type(c, ast->a[n]);
        }
        *qual = (ast->flags[n] & NF_UNIFORM) ? 1 : 2;
        return resolve_type_q(c, ast->a[n], NULL);
    }
    case N_IDENT: case N_FIELD: {
        Val v = check_expr(c, n, 0);
        if (v_err(c, v)) return t->t_error;
        if (!(v.flags & VF_TYPE)) {
            Str s = node_str(c, n);
            error_at(c, n, DIAG_NOT_A_TYPE, "'%.*s' is not a type", (int)s.len, s.ptr);
            return t->t_error;
        }
        return v.type;
    }
    case N_TYPE_GENERIC: {
        Str base = node_str(c, ast->a[n]);
        static const struct { const char *name; u32 dim; bool rw; } tex[] = {
            { "tex1d", TEX_1D, false }, { "tex2d", TEX_2D, false }, { "tex3d", TEX_3D, false },
            { "texcube", TEX_CUBE, false }, { "rwtex1d", TEX_1D, true }, { "rwtex2d", TEX_2D, true },
            { "rwtex3d", TEX_3D, true },
        };
        for (u32 i = 0; i < ARRAY_COUNT(tex); i++) {
            if (!str_eq(base, (Str){ tex[i].name, (i64)strlen(tex[i].name) })) continue;
            u32 args = ast->b[n];
            if (ast_list_count(ast, args) != 1) {
                error_at(c, n, DIAG_ARG_COUNT, "%s takes one texel type: %s<f32x4>", tex[i].name, tex[i].name);
                return t->t_error;
            }
            TypeId e = resolve_type(c, ast_list_items(ast, args)[0]);
            if (ty_is_error(t, e)) return t->t_error;
            TypeId es = ty_scalar(t, e);
            u32 comps = type_kind(t, e) == TY_VECTOR ? (u32)type_get(t, e)->count : 1;
            bool ok = (type_kind(t, es) == TY_FLOAT || type_kind(t, es) == TY_INT) && ty_bits(t, es) == 32 &&
                      !(type_get(t, es)->flags & TF_BF16) && type_kind(t, e) != TY_MATRIX && (comps == 1 || comps == 2 || comps == 4);
            if (!ok) {
                error_at(c, n, DIAG_TYPE_MISMATCH, "texels are f32, u32 or i32, with 1, 2 or 4 components (f32x4, u32x2, ...), "
                         "found %s", TN(c, e, x));
                return t->t_error;
            }
            return type_texture(t, tex[i].dim, tex[i].rw, e);
        }
        error_at(c, ast->a[n], DIAG_NOT_A_TYPE, "'%.*s' does not take type arguments; only textures are generic",
                 (int)base.len, base.ptr);
        return t->t_error;
    }
    case N_TYPE_ARRAY: {
        Val len = comptime_value(c, check_value(c, ast->a[n], 0));
        TypeId elem = resolve_type(c, ast->b[n]);
        if (v_err(c, len) || ty_is_error(t, elem)) return t->t_error;
        if (!(len.flags & VF_CONST) || len.cv.kind != CV_INT) {
            error_at(c, ast->a[n], DIAG_NOT_CONST, "array length must be a compile-time constant");
            return t->t_error;
        }
        if (len.cv.i < 0) {
            error_at(c, ast->a[n], DIAG_OUT_OF_RANGE, "array length cannot be negative");
            return t->t_error;
        }
        return type_array(t, elem, (u64)len.cv.i);
    }
    case N_TYPE_SLICE:
        return type_slice(t, resolve_type(c, ast->a[n]), (ast->flags[n] & NF_CONST) != 0);
    case N_TYPE_PTR:
        return type_ptr(t, resolve_type(c, ast->a[n]), (ast->flags[n] & NF_CONST) != 0);
    case N_TYPE_TUPLE: {
        u32 list = ast->a[n];
        u32 count = ast_list_count(ast, list);
        TypeId elems[32];
        for (u32 i = 0; i < count && i < 32; i++) elems[i] = resolve_type(c, ast_list_items(ast, list)[i]);
        return type_tuple(t, elems, count < 32 ? count : 32);
    }
    case N_TYPE_TYPE:
        return t->t_type;
    case N_TYPE_FN: {   // fn(A, B) -> R, extern "C" fn(A) -> R
        u32 list = ast->a[n];
        u32 count = ast_list_count(ast, list);
        TypeId ps[32];
        if (count > 20) error_at(c, n, DIAG_TYPE_MISMATCH, "a function type takes at most 20 parameters");
        for (u32 i = 0; i < count && i < 20; i++) ps[i] = resolve_type(c, ast_list_items(ast, list)[i]);
        TypeId ret = ast->b[n] ? resolve_type(c, ast->b[n]) : 0;
        return type_fnptr(t, ps, count < 20 ? count : 20, ret, (ast->flags[n] & NF_EXTERN_C) != 0);
    }
    case N_ERROR:
        return t->t_error;
    default:
        error_at(c, n, DIAG_NOT_A_TYPE, "expected a type");
        return t->t_error;
    }
}

static TypeId resolve_type(Checker *c, u32 n) { return resolve_type_q(c, n, NULL); }
