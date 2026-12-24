// check.c: modules, symbols, scopes and declaration resolution.
//
// A module is a directory; every .lane file in it shares one namespace.
// Checking runs in three phases:
//   1. load: lex and parse every file of every reachable module, collecting
//      each top-level declaration into its module's symbol table (imports are
//      followed as they are found, which also detects import cycles);
//   2. resolve: give every symbol its type, constant value or signature,
//      lazily and with cycle detection, so declaration order never matters;
//   3. check: type-check function bodies (check_stmt.c, check_expr.c).
// Generic functions are checked once per distinct set of comptime arguments.

// ---------------------------------------------------------------------------
// Diagnostic codes (spec §14)

enum {
    DIAG_UNKNOWN_NAME        = 20,
    DIAG_DUPLICATE_DECL      = 22,
    DIAG_SHADOWED            = 23,
    DIAG_MODULE_NOT_FOUND    = 24,
    DIAG_IMPORT_CYCLE        = 25,
    DIAG_NOT_A_TYPE          = 26,
    DIAG_NOT_CALLABLE        = 27,
    DIAG_ARG_COUNT           = 28,
    DIAG_NOT_PUBLIC          = 29,
    DIAG_BAD_BUILTIN         = 30,
    DIAG_NEEDS_BODY          = 31,
    DIAG_BAD_LINK            = 32,

    DIAG_MISSING_QUALIFIER   = 101,
    DIAG_VARYING_TO_UNIFORM  = 102,
    DIAG_UNIFORM_UNDER_VCF   = 103,
    DIAG_VARYING_OUTSIDE     = 104,
    DIAG_SPMD_FROM_SCALAR    = 105,
    DIAG_KERNEL_ONLY         = 106,
    DIAG_NESTED_QUALIFIER    = 107,

    DIAG_TYPE_MISMATCH       = 200,
    DIAG_DOES_NOT_FIT        = 201,
    DIAG_BITS_NOT_CONST      = 202,
    DIAG_PACKED_WIDTH        = 203,
    DIAG_MIXED_OPERANDS      = 204,
    DIAG_OUT_OF_RANGE        = 205,
    DIAG_BAD_OPERATOR        = 206,
    DIAG_MISSING_RETURN      = 207,
    DIAG_CONDITION_NOT_BOOL  = 208,
    DIAG_BAD_CONVERSION      = 209,
    DIAG_BAD_KERNEL_ATTR     = 210,
    DIAG_IMMUTABLE           = 211,
    DIAG_NO_FIELD            = 212,
    DIAG_STRUCT_LIT_FIELDS   = 213,
    DIAG_NOT_ASSIGNABLE      = 214,
    DIAG_BITCAST_WIDTH       = 215,
    DIAG_ENUM_VALUE          = 216,
    DIAG_CONCAT_WIDTH        = 217,
    DIAG_NOT_CONST           = 218,
    DIAG_RECURSIVE_DEF       = 219,
    DIAG_SWITCH_EXHAUSTIVE   = 221,
    DIAG_SWITCH_DUPLICATE    = 222,
    DIAG_UNDEFINED_VALUE     = 223,
    DIAG_UNINITIALIZED       = 224,
    DIAG_UNUSED_RESULT       = 225,
    DIAG_BREAK_IN_FOREACH    = 226,
    DIAG_NOT_IN_LOOP         = 227,
    DIAG_STATIC_ASSERT       = 228,
    DIAG_COMPTIME_FAILED     = 229,
    DIAG_COMPTIME_FUEL       = 230,
    DIAG_STAGE_INTERFACE     = 231,   // vertex/fragment inputs, outputs and their attributes
    DIAG_STAGE_ONLY          = 232,   // vertex_id, discard, ddx ... outside the stage they belong to
    DIAG_NOT_IN_STAGE        = 233,   // lane_count, cross-lane operations, foreach ... in a stage
    DIAG_CANNOT_INFER        = 234,   // { ... } or .member where no struct or enum type is expected
    DIAG_NO_ENUM_MEMBER      = 235,   // E.member or .member that E does not have
    DIAG_FSTRING_TYPE        = 236,   // an f-string hole of a type with no formatter
    DIAG_FSTRING_SPEC        = 237,   // a malformed hole spec, or one that does not suit the type
    DIAG_FSTRING_PLACE       = 238,   // an f-string where no @fmt parameter takes it
    DIAG_FMT_SINK            = 239,   // a malformed @fmt parameter
    DIAG_RAY_QUERY           = 240,   // a ray query used outside the let that names it

    DIAG_NEEDS_GATHER        = 301,
    DIAG_SPMD_RECURSION      = 302,
    DIAG_CONST_MEMORY        = 303,
};

// ---------------------------------------------------------------------------
// Data structures

typedef struct ConstVal {
    u8   kind;      // CV_NONE, CV_INT, CV_BOOL
    bool big;       // CV_INT: value is above INT64_MAX (only untyped literals)
    i64  i;
} ConstVal;
enum { CV_NONE, CV_INT, CV_BOOL };

typedef struct Field {
    Str    name;
    TypeId type;
    u32    node;
    u32    bit_offset;   // packed structs
    u64    offset;       // structs: byte offset (scalar block layout)
    bool   has_def;      // declared with a default: name: T = value
    u64    def_bits;     // the default's bits (a scalar or null); a string's length
    const u8 *def_bytes; // a vector or matrix default in memory layout, or a string's text
    u8     io;           // stage interface: FIO_* from @position, @depth, @target(n), @clip_distance
    u8     interp;       // FINTERP_*: @flat, @noperspective
    u8     target;       // @target(n)
    u8     meta;         // has attributes that are metadata (@range(0, 1), @hidden): read with meta.attr
    u32    attrs;        // the field's attribute list (0: none), in its struct's unit
} Field;

enum { FIO_NONE, FIO_POSITION, FIO_DEPTH, FIO_TARGET, FIO_CLIP };
enum { FINTERP_SMOOTH, FINTERP_FLAT, FINTERP_NOPERSPECTIVE };

typedef struct EnumValue {
    Str name;
    i64 value;
} EnumValue;

typedef struct Param {
    Str    name;
    TypeId type;
    u32    node;
    u8     varying;
    u8     comptime;
    u8     is_type;      // comptime T: type
    u8     fmt;          // @fmt: takes f-strings (fstring.c)
} Param;

typedef struct FnSig {
    Param *params;
    u32    param_count;
    TypeId ret;
    u8     ret_varying;
} FnSig;

typedef enum SymKind { SYM_CONST, SYM_GLOBAL, SYM_FN, SYM_TYPE, SYM_IMPORT, SYM_TEST } SymKind;
enum { FK_FN, FK_SPMD, FK_KERNEL, FK_VERTEX, FK_FRAGMENT };

// Kernels and stages: entry points the GPU starts, never called by Lane code.
static bool fk_entry(u8 k) { return k == FK_KERNEL || k == FK_VERTEX || k == FK_FRAGMENT; }
static bool fk_stage(u8 k) { return k == FK_VERTEX || k == FK_FRAGMENT; }
enum { RES_NONE, RES_ACTIVE, RES_DONE };

typedef struct Symbol {
    u8       kind, state, is_pub, fn_kind;
    u8       is_extern, is_generic, layout_state;
    u8       c_abi;            // extern "C" fn with a body: a Lane function C can call
    u8       exported;         // @export: a dll output exports it by name
    u16      builtin;          // @builtin("...") id
    Str      link;             // extern "C" fn: @link("library"), the DLL (and import library) it comes from
    void    *ffi;              // the interpreter: the function, once loaded from `link`
    Str      name;
    u32      module, unit;
    u32      node;             // the declaration, with any ATTRS wrapper removed
    u32      attrs;            // attribute list, 0 = none
    TypeId   type;             // constants and globals: value type; types: the type
    TypeId   backing;          // packed structs and enums: the backing integer type
    ConstVal value;
    u32      import_module;
    FnSig    sig;
    u32      grid_dims;
    Field   *fields;
    u32      field_count;
    EnumValue *values;
    u32      value_count;
    u64      size, align;
    u8       body_state;       // BODY_*: functions and tests
    u16      active_bodies;    // bodies of this function being checked right now
    bool     clobbered;        // another instance's check overwrote this body's node info
    u8      *const_bytes;      // constants that are not numbers: the value computed at compile time
    u32      link_sym;         // a union: its tag enum (`U.Tag`); a tag enum: its union
} Symbol;

enum { BODY_NONE, BODY_ACTIVE, BODY_DONE };

// What the checker learned about one syntax node, kept for lowering to IR.
// Expressions record their type before and after implicit conversion, and
// names and calls record what they resolved to.
typedef struct NodeInfo {
    TypeId type;       // the expression's own type
    TypeId final;      // its type after implicit conversion (== type when none)
    u16    flags;      // VF_* (check_expr.c)
    u8     varying;
    u8     pattern;    // PAT_*
    u8     kind;       // NK_*: what the node resolved to
    u8     deref;      // field or index went through a pointer
    u32    ref;        // depends on kind (symbol, field index, builtin id, local kind)
    u32    ref2;       // depends on kind (declaring node of a local, instance id + 1)
    i64    cv;         // compile-time value when flags has VF_CONST
} NodeInfo;

enum {
    NK_NONE,
    NK_LOCAL,          // ident naming a local: ref = LK_*, ref2 = declaring node
    NK_LOCAL_DECL,     // a declaring node (let, var, param, loop variable): type, varying
    NK_SYMBOL,         // ident or module member naming a symbol: ref = symbol
    NK_BUILTIN_VALUE,  // lane_id, global_id, ...: ref = BV_*
    NK_FIELD,          // struct or packed struct field: ref = field index
    NK_SWIZZLE,
    NK_BITS,           // x.bits
    NK_BITS_INDEX,     // x.bits[i]
    NK_BITS_RANGE,     // x.bits[a..b]
    NK_BITS_PART,      // x.bits[o +: n]
    NK_INDEX,          // a[i] on an array, vector, slice or pointer to array
    NK_SLICE,          // a[lo..hi]
    NK_CALL_FN,        // ref = symbol, ref2 = instance id + 1 (0: not generic)
    NK_CALL_BUILTIN,   // ref = builtin id, ref2 = symbol of the std declaration (0: none)
    NK_CALL_CONVERT,   // T(x...)
    NK_FIELD_INIT,     // struct literal field: ref = field index
    NK_SLICE_PTR,      // s.ptr
    NK_UNION_MAKE,     // a tagged union's value: U{ v = x }, U.v, .v (ref = variant index)
    NK_CALL_PTR,       // a call through a function value
};

enum { BV_LANE_ID = 1, BV_LANE_COUNT, BV_GLOBAL_ID, BV_LOCAL_ID, BV_GROUP_ID, BV_GROUP_COUNT, BV_SUBGROUP_ID,
       BV_VERTEX_ID, BV_INSTANCE_ID, BV_DRAW_ID, BV_FRAG_COORD, BV_FRONT_FACING, BV_SAMPLE_ID };

typedef struct Unit {
    const char *path;
    Str         text;
    u32         file;          // index in Diags.files
    Tokens      toks;
    Ast         ast;
    u8         *node_varying;  // uniformity inference results, one byte per node
    u32         info_committed, varying_committed;   // nodes the two tables have pages for
    NodeInfo   *info;          // one per node, filled by checking
    u32        *line_starts;   // offsets of line starts (unit_line_starts), for code generation's line tables
    u32         line_start_count;
} Unit;

// The unit's table of line starts (made on first use; not thread safe: made before code generation's threads start).
static void unit_line_starts(Arena *arena, Unit *u) {
    if (u->line_starts) return;   // (threads may make it at once: the same table; count before pointer)
    u32 n = 1;
    for (i64 i = 0; i < u->text.len; i++) n += u->text.ptr[i] == '\n';
    u32 *ls = arena_array(arena, u32, n + 1);
    ls[0] = 0;
    u32 k = 1;
    for (i64 i = 0; i < u->text.len; i++) if (u->text.ptr[i] == '\n') ls[k++] = (u32)i + 1;
    u->line_start_count = k;
    MemoryBarrier();
    u->line_starts = ls;
}

// Line and column (1-based) of a byte offset, by the unit's line table.
static void unit_line_col(Unit *u, u32 off, u32 *line, u32 *col) {
    if (off > (u32)u->text.len) off = (u32)u->text.len;
    u32 lo = 0, hi = u->line_start_count;   // the last line start <= off
    while (hi - lo > 1) { u32 mid = (lo + hi) / 2; if (u->line_starts[mid] <= off) lo = mid; else hi = mid; }
    *line = lo + 1;
    *col = off - u->line_starts[lo] + 1;
}

enum { MOD_NEW, MOD_COLLECTING, MOD_READY };

typedef struct Module {
    char  *key;                // canonical directory or file path
    char  *display;            // for messages: std.reduce, or the path
    Unit  *units;
    u32    unit_count;
    u8     state;
    bool   broken;             // has syntax errors: not collected or checked
    u8     source_hash[32], implementation[32]; // own source and transitive implementation
    bool   hashing, hashed;
    bool   checked_cached;     // successful body checks reused by the manifest pass
    bool   evaluated;          // compile-time execution can observe imported bodies
    bool   uses_fmt;           // implicit std.fmt dependency through an @fmt sink
    bool   root;               // named on the command line (not only imported)
    u32   *table;              // symbol name hash table: symbol index + 1
    u32    table_cap;
    u32   *syms;               // every symbol, in declaration order
    u32    sym_count, sym_cap;
    char  *import_root;        // import_path's base for non-std imports (found once): the project directory, or ""
    bool   import_project;     // import_root holds project.lane
} Module;

typedef struct Binding {
    Str      name;
    bool     is_type;
    TypeId   type;
    ConstVal value;
} Binding;

typedef struct Instance {
    u32      sym;
    Binding *bindings;
    u32      binding_count;
    FnSig    sig;
    u8       body_state;
} Instance;

enum { LK_LET, LK_VAR, LK_PARAM, LK_LOOP, LK_TYPE, LK_CONST, LK_SHARED };
enum { PAT_NONE, PAT_LINEAR, PAT_LINEAR_X };

typedef struct Local {
    Str      name;
    TypeId   type;
    ConstVal value;
    u32      node;             // declaring node: the key for uniformity inference
    u8       kind;
    u8       varying;
    u8       explicit_q;       // uniformity was written, not inferred
    u8       mutable_;
    u8       pattern;
} Local;

typedef struct FnCtx {
    u32    id;                 // this checking pass: owns the diagnostics it reports
    u32    sym;
    u32    instance;           // 0 = not generic, else index + 1
    u8     kind;               // FK_*
    bool   is_test;
    u32    grid_dims;
    TypeId ret;
    bool   ret_varying;
    u32    vcf;                // nesting depth of varying control flow
    bool   lanes_off;          // a varying return happened earlier in the function
    u32    loop_depth;
    bool   loop_lanes_off[64];
    bool   loop_is_foreach[64];
    bool   changed;            // uniformity inference changed: check again
    u32    unroll_floor;       // loop_depth outside the innermost comptime for: break/continue must be deeper
} FnCtx;

// The copies of one `comptime for` body, one per iteration, made once and
// reused by every check of the function (and every generic instance).
typedef struct Unrolled {
    u32  mod, unit, node;
    u32 *bodies;
    u32  count, cap;
} Unrolled;

typedef struct Job {
    u32 sym;
    u32 instance;              // 0 = none, else index + 1
} Job;

typedef struct Checker {
    Arena    *arena;
    u32       atomic_index[8];  // the indexing nodes of an atomic's `&a[i].f[j]`: addresses per lane, not gathers (threads.c)
    u32       atomic_index_count;
    u32       query_init;       // the initializer of a `let`: the one place a ray query may be a value
    Diags    *diags;
    Types     types;

    Module  **modules;
    u32       module_count, module_cap;
    Symbol  **syms;
    u32       sym_count, sym_cap;
    Instance **instances;
    u32       instance_count, instance_cap;
    Job      *jobs;
    u32       job_count, job_cap;
    u32      *edges;           // call graph: (caller, callee) pairs
    u32       edge_count, edge_cap;
    Local    *locals;
    u32       local_count, local_cap;

    char      std_root[1024];
    struct IrModule *ir;       // created on first use (lane ir/test/build, or compile-time evaluation)
    bool      lower_all;       // lower every function body after checking it, not only those run at compile time
    struct { char *dir; Str text; } proj_imports[32];   // project.imports files read so far (text.ptr NULL: none)
    void    (*lowered)(void *ctx, struct Checker *c, u32 fi);   // after each function is lowered (native_par.c)
    struct Prefetch *prefetch;   // modules read, lexed and parsed ahead (prefetch.c), or NULL
    void     *lowered_ctx;
    u32       proj_import_count;
    u32       comptime_depth;
    u32      *diag_owner;      // per diagnostic: the checking pass that reported it (0: none)
    u32       diag_owner_count, diag_owner_cap;
    u32       next_body_id;
    u32       fmt_module;      // std.fmt (index + 1), loaded when a module declares an @fmt parameter
    Unrolled *unrolled;        // comptime for bodies
    u32       unrolled_count, unrolled_cap;
    u64      *attr_values;     // meta.attr values that are not numbers: a float's bits, or where a string literal is
    u32       attr_value_count, attr_value_cap;
    u32       sym_c_callback;  // the runtime's lane_c_callback (symbol + 1), made when a callback is taken

    // Current context.
    u32       mod, unit;
    u32       scope_base;      // locals below this belong to an outer function
    FnCtx    *fn;
} Checker;

#define GROW(c, arr, count, cap) do { \
        if ((count) == (cap)) { \
            u32 nc_ = (cap) ? (cap) * 2 : 16; \
            void *n_ = arena_push((c)->arena, sizeof(*(arr)) * (u64)nc_, 16); \
            if (count) memcpy(n_, (arr), sizeof(*(arr)) * (count)); \
            *(void **)&(arr) = n_; \
            (cap) = nc_; \
        } \
    } while (0)

// ---------------------------------------------------------------------------
// Context helpers

static Module *cur_module(Checker *c) { return c->modules[c->mod]; }
static Unit *cur_unit(Checker *c) { return &c->modules[c->mod]->units[c->unit]; }
static Ast *cur_ast(Checker *c) { return &cur_unit(c)->ast; }

// The per-node tables never move: `comptime for` adds nodes (copies of its
// body) while checking, when callers may hold pointers into them. Each is a
// reservation of address space with pages committed as nodes arrive (zeroed).
#define NODE_TABLE_MAX (1u << 22)

static void *node_table(void *base, u64 elem, u32 *committed, u32 n) {
    if (!base) base = VirtualAlloc(NULL, elem * NODE_TABLE_MAX, MEM_RESERVE, PAGE_READWRITE);
    if (!base || n >= NODE_TABLE_MAX) {
        fprintf(stderr, "error: more than %u syntax nodes in one file\n", NODE_TABLE_MAX);
        exit(2);
    }
    if (n >= *committed) {
        u32 want = (n + 1 + 65535) & ~65535u;
        if (want > NODE_TABLE_MAX) want = NODE_TABLE_MAX;
        if (!VirtualAlloc(base, elem * want, MEM_COMMIT, PAGE_READWRITE)) {
            fprintf(stderr, "error: out of memory for the checker's node tables\n");
            exit(2);
        }
        *committed = want;
    }
    return base;
}

static NodeInfo *ninfo(Checker *c, u32 n) {
    Unit *u = cur_unit(c);
    if (!u->info || n >= u->info_committed) {
        u32 need = n > u->ast.count ? n : u->ast.count;
        u->info = node_table(u->info, sizeof(NodeInfo), &u->info_committed, need);
    }
    return &u->info[n];
}

static Str tok_str(Unit *u, u32 tok) {
    return (Str){ u->text.ptr + u->toks.offset[tok], u->toks.length[tok] };
}
static Str node_str(Checker *c, u32 node) { return tok_str(cur_unit(c), cur_ast(c)->token[node]); }

typedef struct SavedCtx {
    u32    mod, unit, scope_base;
    FnCtx *fn;
} SavedCtx;

static SavedCtx ctx_enter(Checker *c, u32 mod, u32 unit) {
    SavedCtx s = { c->mod, c->unit, c->scope_base, c->fn };
    c->mod = mod;
    c->unit = unit;
    c->scope_base = c->local_count;
    c->fn = NULL;
    return s;
}

static void ctx_leave(Checker *c, SavedCtx s) {
    c->local_count = c->scope_base;
    c->mod = s.mod;
    c->unit = s.unit;
    c->scope_base = s.scope_base;
    c->fn = s.fn;
}

static bool in_spmd(Checker *c) { return c->fn && c->fn->kind != FK_FN; }
static bool in_kernel(Checker *c) { return c->fn && c->fn->kind == FK_KERNEL; }
static bool in_stage(Checker *c) { return c->fn && fk_stage(c->fn->kind); }
static bool in_vcf(Checker *c) {
    if (!c->fn) return false;
    FnCtx *f = c->fn;
    return f->vcf > 0 || f->lanes_off || (f->loop_depth && f->loop_lanes_off[f->loop_depth - 1]);
}

// ---------------------------------------------------------------------------
// Diagnostics

// Keeps diag_owner as long as the diagnostics list; new entries have no owner.
static void sync_diag_owners(Checker *c) {
    u32 n = c->diags->count;
    if (n > c->diag_owner_cap) {
        u32 cap = c->diag_owner_cap ? c->diag_owner_cap * 2 : 64;
        while (cap < n) cap *= 2;
        u32 *o = arena_array(c->arena, u32, cap);
        if (c->diag_owner_count) memcpy(o, c->diag_owner, sizeof(u32) * c->diag_owner_count);
        c->diag_owner = o;
        c->diag_owner_cap = cap;
    }
    for (u32 i = c->diag_owner_count; i < n; i++) c->diag_owner[i] = 0;
    c->diag_owner_count = n;
}

static void note_diag_owner(Checker *c) {
    sync_diag_owners(c);
    if (c->diags->count) c->diag_owner[c->diags->count - 1] = c->fn ? c->fn->id : 0;
}

// Removes the diagnostics a checking pass reported from `from` on, keeping
// those other checks reported in between (a constant resolved, or a body
// checked for compile-time evaluation).
static void drop_diags_of(Checker *c, u32 from, u32 owner) {
    sync_diag_owners(c);
    Diags *d = c->diags;
    u32 w = from;
    for (u32 i = from; i < d->count; i++) {
        if (c->diag_owner[i] == owner) {
            if (d->items[i].severity == DIAG_ERROR) d->error_count--;
            continue;
        }
        d->items[w] = d->items[i];
        c->diag_owner[w] = c->diag_owner[i];
        w++;
    }
    d->count = w;
    c->diag_owner_count = w;
}

// Removes diagnostics from `mid` on that repeat one from `from`..`mid` (the
// same code, place and message): what a comptime for's later copies of its
// body report again.
static void drop_repeated_diags(Checker *c, u32 from, u32 mid) {
    sync_diag_owners(c);
    Diags *d = c->diags;
    u32 w = mid;
    for (u32 i = mid; i < d->count; i++) {
        bool seen = false;
        for (u32 j = from; j < mid && !seen; j++) {
            Diag *a = &d->items[i], *b = &d->items[j];
            seen = a->code == b->code && a->file == b->file && a->offset == b->offset && strcmp(a->message, b->message) == 0;
        }
        if (seen) {
            if (d->items[i].severity == DIAG_ERROR) d->error_count--;
            continue;
        }
        d->items[w] = d->items[i];
        c->diag_owner[w] = c->diag_owner[i];
        w++;
    }
    d->count = w;
    c->diag_owner_count = w;
}

static u32 count_errors_of(Checker *c, u32 from, u32 owner) {
    sync_diag_owners(c);
    u32 n = 0;
    for (u32 i = from; i < c->diags->count; i++) {
        if (c->diag_owner[i] == owner && c->diags->items[i].severity == DIAG_ERROR) n++;
    }
    return n;
}

static void error_span(Checker *c, u32 offset, u32 length, u16 code, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    diag_emitv(c->diags, DIAG_ERROR, code, cur_unit(c)->file, offset, length, fmt, args);
    va_end(args);
    note_diag_owner(c);
}

static void error_at(Checker *c, u32 node, u16 code, const char *fmt, ...) {
    Unit *u = cur_unit(c);
    u32 tok = u->ast.token[node];
    va_list args;
    va_start(args, fmt);
    diag_emitv(c->diags, DIAG_ERROR, code, u->file, u->toks.offset[tok], u->toks.length[tok], fmt, args);
    va_end(args);
    note_diag_owner(c);
}

// Compile-time evaluation (comptime.c): runs a checked expression in the
// interpreter and writes its value, in memory layout, to `out`.
static bool comptime_eval(Checker *c, u32 node, TypeId type, u8 *out);
static u32 module_gpu_lanes(Checker *c, u32 mod);   // comptime.c
static bool type_has_pointers(Checker *c, TypeId id);   // comptime.c
static u32 comptime_blocker(Checker *c, u32 node);   // the first runtime value an expression uses, or 0

#define TN(c, ty, buf) type_name(&(c)->types, (ty), (buf), sizeof(buf))

// ---------------------------------------------------------------------------
// Symbol tables

static u64 str_hash(Str s) {
    u64 h = 1469598103934665603ull;
    for (i64 i = 0; i < s.len; i++) h = hash_mix(h, (u8)s.ptr[i]);
    return h;
}

static void module_table_insert(Checker *c, Module *m, u32 sym) {
    if ((m->sym_count + 1) * 2 > m->table_cap) {
        u32 cap = m->table_cap ? m->table_cap * 2 : 64;
        u32 *t = arena_array(c->arena, u32, cap);
        for (u32 i = 0; i < m->table_cap; i++) {
            u32 v = m->table[i];
            if (!v) continue;
            u32 j = (u32)str_hash(c->syms[v - 1]->name) & (cap - 1);
            while (t[j]) j = (j + 1) & (cap - 1);
            t[j] = v;
        }
        m->table = t;
        m->table_cap = cap;
    }
    u32 j = (u32)str_hash(c->syms[sym]->name) & (m->table_cap - 1);
    while (m->table[j]) j = (j + 1) & (m->table_cap - 1);
    m->table[j] = sym + 1;
}

// Returns symbol index + 1, or 0.
static u32 module_lookup(Checker *c, Module *m, Str name) {
    if (!m->table_cap) return 0;
    u32 j = (u32)str_hash(name) & (m->table_cap - 1);
    while (m->table[j]) {
        u32 v = m->table[j];
        if (str_eq(c->syms[v - 1]->name, name)) return v;
        j = (j + 1) & (m->table_cap - 1);
    }
    return 0;
}

static u32 new_symbol(Checker *c, u32 mod, u32 unit, SymKind kind, Str name, u32 node, u32 attrs) {
    GROW(c, c->syms, c->sym_count, c->sym_cap);
    Symbol *s = arena_item(c->arena, Symbol);
    s->kind = (u8)kind;
    s->name = name;
    s->module = mod;
    s->unit = unit;
    s->node = node;
    s->attrs = attrs;
    c->syms[c->sym_count] = s;
    return c->sym_count++;
}

// ---------------------------------------------------------------------------
// Locals

static i64 find_local(Checker *c, Str name) {
    for (u32 i = c->local_count; i > c->scope_base; i--) {
        if (str_eq(c->locals[i - 1].name, name)) return (i64)(i - 1);
    }
    return -1;
}

static u32 push_local(Checker *c, Local l, u32 node) {
    if (find_local(c, l.name) >= 0 && l.name.len && !(l.name.len == 1 && l.name.ptr[0] == '_')) {
        char buf[64];
        snprintf(buf, sizeof buf, "%.*s", (int)l.name.len, l.name.ptr);
        error_at(c, node, DIAG_SHADOWED, "'%s' is already declared in this function; pick a different name", buf);
    }
    GROW(c, c->locals, c->local_count, c->local_cap);
    c->locals[c->local_count] = l;
    if (node) {
        NodeInfo *ni = ninfo(c, node);
        ni->kind = NK_LOCAL_DECL;
        ni->type = ni->final = l.type;
        ni->varying = l.varying;
        ni->pattern = l.pattern;
        ni->ref = l.kind;
    }
    return c->local_count++;
}

// ---------------------------------------------------------------------------
// Module loading and declaration collection

static void collect_module(Checker *c, u32 mod);

static bool path_is_dir(const char *path) {
    DWORD a = GetFileAttributesA(path);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

static char *arena_strdup(Arena *a, const char *s) {
    size_t n = strlen(s);
    char *d = arena_array(a, char, n + 1);
    memcpy(d, s, n);
    return d;
}

static int compare_names(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

// Finds an already-loaded module by path, or loads it: reads, lexes and
// parses its files. Returns the module index, or UINT32_MAX if it has no files.
static bool prefetch_take(Checker *c, Module *m, const char *path);   // prefetch.c

static u32 load_module(Checker *c, const char *raw_path, const char *display) {
    char path[1024];
    DWORD plen = GetFullPathNameA(raw_path, sizeof path, path, NULL);
    if (plen == 0 || plen >= sizeof path) snprintf(path, sizeof path, "%s", raw_path);
    for (u32 i = 0; i < c->module_count; i++) {
        if (_stricmp(c->modules[i]->key, path) == 0) return i;
    }
    if (c->prefetch) {   // read, lexed and parsed already (prefetch.c)
        Module *m = arena_item(c->arena, Module);
        if (prefetch_take(c, m, path)) {
            m->key = arena_strdup(c->arena, path);
            m->display = arena_strdup(c->arena, display);
            GROW(c, c->modules, c->module_count, c->module_cap);
            c->modules[c->module_count] = m;
            return c->module_count++;
        }
    }

    char *files[512];
    u32 nfiles = 0;
    if (path_is_dir(path)) {
        char pattern[1024];
        snprintf(pattern, sizeof pattern, "%s\\*.lane", path);
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA(pattern, &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                if (nfiles == ARRAY_COUNT(files)) break;
                char full[1024];
                snprintf(full, sizeof full, "%s\\%s", path, fd.cFileName);
                files[nfiles++] = arena_strdup(c->arena, full);
            } while (FindNextFileA(h, &fd));
            FindClose(h);
        }
        qsort(files, nfiles, sizeof(char *), compare_names);
    } else if (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES) {
        files[nfiles++] = arena_strdup(c->arena, path);
    }
    if (nfiles == 0) return UINT32_MAX;

    Module *m = arena_item(c->arena, Module);
    m->key = arena_strdup(c->arena, path);
    m->display = arena_strdup(c->arena, display);
    m->units = arena_array(c->arena, Unit, nfiles);
    for (u32 i = 0; i < nfiles; i++) {
        Unit *u = &m->units[m->unit_count];
        u->path = files[i];
        u64 _tr = time_now_ns();
        bool _read = read_entire_file(c->arena, files[i], &u->text);
        g_time_read += time_now_ns() - _tr;
        if (!_read) {
            fprintf(stderr, "error: cannot read '%s'\n", files[i]);
            m->broken = true;
            continue;
        }
        u->file = diags_add_file(c->diags, files[i], u->text);
        u64 _tp = time_now_ns();
        u32 errs = lex_file(c->arena, c->diags, u->file, u->text, &u->toks);
        u64 _tq = time_now_ns();
        g_time_lex += _tq - _tp;
        errs += parse_file(c->arena, c->diags, u->file, u->text, &u->toks, &u->ast);
        g_time_parse += time_now_ns() - _tq;
        if (errs) m->broken = true;
        m->unit_count++;
    }

    GROW(c, c->modules, c->module_count, c->module_cap);
    c->modules[c->module_count] = m;
    return c->module_count++;
}

// project.imports maps a leading module name to its directory. Resolve
// relative paths against the declaring project, never the process cwd.
static bool read_entire_file(Arena *arena, const char *path, Str *out);

static void project_import(Checker *c, char *base, size_t cap, const char **rest, i64 *len) {
    Str text = { 0 };
    u32 k = 0;
    while (k < c->proj_import_count && _stricmp(c->proj_imports[k].dir, base) != 0) k++;
    if (k < c->proj_import_count) text = c->proj_imports[k].text;
    else {   // read once per project directory
        char path[1100];
        snprintf(path, sizeof path, "%s\\project.imports", base);
        if (GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES || !read_entire_file(c->arena, path, &text)) text = (Str){ 0 };
        if (c->proj_import_count < ARRAY_COUNT(c->proj_imports)) {
            c->proj_imports[c->proj_import_count].dir = arena_strdup(c->arena, base);
            c->proj_imports[c->proj_import_count++].text = text;
        }
    }
    if (!text.ptr) return;
    i64 prefix = 0;
    while (prefix < *len && (*rest)[prefix] != '.') prefix++;
    char line[2048];
    i64 at = 0;
    while (at < text.len) {
        i64 e = at;
        while (e < text.len && text.ptr[e] != '\n') e++;
        i64 ln = e - at < (i64)sizeof line - 1 ? e - at : (i64)sizeof line - 1;
        memcpy(line, text.ptr + at, (size_t)ln);
        line[ln] = 0;
        at = e + 1;
        line[strcspn(line, "\r\n")] = 0;
        char *eq = strchr(line, '=');
        if (!eq || eq - line != prefix || memcmp(line, *rest, (size_t)prefix)) continue;
        char *dir = eq + 1;
        char joined[3200];
        if (!*dir) { base[0] = 0; break; }
        if (dir[0] == '\\' || dir[0] == '/' || dir[1] == ':') snprintf(joined, sizeof joined, "%s", dir);
        else snprintf(joined, sizeof joined, "%s\\%s", base, dir);
        DWORD n = GetFullPathNameA(joined, (DWORD)cap, base, NULL);
        if (!n || n >= cap) base[0] = 0;
        if (prefix < *len) prefix++;
        *rest += prefix;
        *len -= prefix;
        break;
    }
}

// std.a.b -> <std_root>\a\b; other imports resolve against the project root:
// the nearest directory above the importing module that holds project.lane,
// or else the importing module's own directory.
static void import_path(Checker *c, Module *from, Str dotted, char *out, size_t size, char *display,
                        size_t dsize) {
    snprintf(display, dsize, "%.*s", (int)dotted.len, dotted.ptr);
    const char *rest = dotted.ptr;
    i64 rest_len = dotted.len;
    char base[1024];
    if (dotted.len >= 4 && memcmp(dotted.ptr, "std.", 4) == 0) {
        snprintf(base, sizeof base, "%s", c->std_root);
        rest += 4;
        rest_len -= 4;
    } else {
        if (!from->import_root) {   // (the same for every import of the module: probed once)
            snprintf(base, sizeof base, "%s", from->key);
            if (!path_is_dir(base)) {                       // single-file module: its folder
                char *slash = strrchr(base, '\\');
                if (slash) *slash = 0;
            }
            char probe[1100];
            char dir[1024];
            snprintf(dir, sizeof dir, "%s", base);
            for (;;) {
                snprintf(probe, sizeof probe, "%s\\project.lane", dir);
                if (GetFileAttributesA(probe) != INVALID_FILE_ATTRIBUTES) {
                    snprintf(base, sizeof base, "%s", dir);
                    from->import_project = true;
                    break;
                }
                char *slash = strrchr(dir, '\\');
                if (!slash) break;
                *slash = 0;
            }
            from->import_root = arena_strdup(c->arena, base);
        }
        snprintf(base, sizeof base, "%s", from->import_root);
        if (from->import_project) project_import(c, base, sizeof base, &rest, &rest_len);
    }
    if (!base[0] || strlen(base) + 1 + (size_t)rest_len >= size) {
        snprintf(out, size, "<invalid import path>");
        return;
    }
    if (!rest_len) { snprintf(out, size, "%s", base); return; }
    size_t n = (size_t)snprintf(out, size, "%s\\", base);
    for (i64 i = 0; i < rest_len && n + 1 < size; i++) out[n++] = rest[i] == '.' ? '\\' : rest[i];
    out[n] = 0;
}

static Str path_text(Checker *c, u32 node) {
    // The dotted text of an import path: the source span from the first to the last token.
    Ast *ast = cur_ast(c);
    Unit *u = cur_unit(c);
    u32 last = ast->token[node];
    u32 first_node = node;
    while (ast->kind[first_node] == N_FIELD) first_node = ast->a[first_node];
    u32 first = ast->token[first_node];
    u32 start = u->toks.offset[first];
    u32 end = u->toks.offset[last] + u->toks.length[last];
    return (Str){ u->text.ptr + start, end - start };
}

static u32 attr_list_find(Checker *c, u32 attrs, const char *name) {
    if (!attrs) return 0;
    Ast *ast = cur_ast(c);
    u32 n = ast_list_count(ast, attrs);
    const u32 *items = ast_list_items(ast, attrs);
    for (u32 i = 0; i < n; i++) {
        if (str_eq(node_str(c, items[i]), (Str){ name, (i64)strlen(name) })) return items[i];
    }
    return 0;
}

static u16 builtin_by_qualified_name(Str name);   // check_expr.c
static void fmt_load(Checker *c);                  // fstring.c

static void collect_decl(Checker *c, u32 mod, u32 unit, u32 decl) {
    Ast *ast = cur_ast(c);
    u32 attrs = 0;
    if (ast->kind[decl] == N_ATTRS) {
        attrs = ast->a[decl];
        decl = ast->b[decl];
    }
    NodeKind k = (NodeKind)ast->kind[decl];
    bool is_pub = (ast->flags[decl] & NF_PUB) != 0;
    SymKind sk;
    Str name = node_str(c, decl);
    switch (k) {
    case N_IMPORT: {
        Str dotted = path_text(c, ast->a[decl]);
        name = ast->b[decl] ? node_str(c, ast->b[decl]) : node_str(c, ast->a[decl]);
        char path[1024], display[256];
        import_path(c, cur_module(c), dotted, path, sizeof path, display, sizeof display);
        u32 target = load_module(c, path, display);
        Module *tm;
        if (target == UINT32_MAX) {
            error_at(c, ast->a[decl], DIAG_MODULE_NOT_FOUND, "module '%s' not found (looked in %s)", display, path);
            // A placeholder keeps uses of the import quiet: one error, not one per use.
            tm = arena_item(c->arena, Module);
            tm->key = arena_strdup(c->arena, path);
            tm->display = arena_strdup(c->arena, display);
            tm->broken = true;
            tm->state = MOD_READY;
            GROW(c, c->modules, c->module_count, c->module_cap);
            c->modules[c->module_count] = tm;
            target = c->module_count++;
        }
        tm = c->modules[target];
        if (tm->state == MOD_COLLECTING) {
            error_at(c, ast->a[decl], DIAG_IMPORT_CYCLE,
                     "importing '%s' creates an import cycle; imports must form a DAG", display);
        } else if (tm->state == MOD_NEW) {
            collect_module(c, target);
        }
        Module *m = c->modules[mod];
        u32 existing = module_lookup(c, m, name);
        if (existing && c->syms[existing - 1]->kind == SYM_IMPORT && c->syms[existing - 1]->import_module == target) {
            return;   // another file of the module imports it too: each file states what it uses
        }
        u32 s = new_symbol(c, mod, unit, SYM_IMPORT, name, decl, attrs);
        c->syms[s]->import_module = target;
        c->syms[s]->state = RES_DONE;
        sk = SYM_IMPORT;
        if (existing) {
            error_at(c, decl, DIAG_DUPLICATE_DECL, "'%.*s' is already declared in this module", (int)name.len, name.ptr);
            return;
        }
        GROW(c, m->syms, m->sym_count, m->sym_cap);
        m->syms[m->sym_count++] = s;
        module_table_insert(c, m, s);
        return;
    }
    case N_CONST:         sk = SYM_CONST; break;
    case N_VAR:           sk = SYM_GLOBAL; break;
    case N_FN:            sk = SYM_FN; break;
    case N_STRUCT: case N_PACKED_STRUCT: case N_ENUM: case N_RESOURCES: case N_TYPE_ALIAS: case N_UNION:
        sk = SYM_TYPE; break;
    case N_TEST: case N_BENCH:
        sk = SYM_TEST; break;
    default:
        return;   // ERROR nodes and the like: the parser already reported them
    }

    u32 s = new_symbol(c, mod, unit, sk, name, decl, attrs);
    Symbol *sym = c->syms[s];
    sym->is_pub = is_pub;

    if (sk == SYM_TYPE && k != N_TYPE_ALIAS) {   // an alias's type comes when it is resolved
        TypeKind tk = k == N_STRUCT ? TY_STRUCT : k == N_PACKED_STRUCT ? TY_PACKED : k == N_ENUM ? TY_ENUM
                    : k == N_UNION ? TY_UNION : TY_RESOURCES;
        sym->type = type_nominal(&c->types, tk, s, name);
    }
    if (k == N_UNION) {
        // Its tag is an enum of its own, named U.Tag, with a member per variant: tag_of(u) gives one.
        char *tn = arena_array(c->arena, char, (u64)name.len + 5);
        memcpy(tn, name.ptr, (size_t)name.len);
        memcpy(tn + name.len, ".Tag", 5);
        Str tag_name = { tn, name.len + 4 };
        u32 ts = new_symbol(c, mod, unit, SYM_TYPE, tag_name, decl, 0);
        c->syms[ts]->type = type_nominal(&c->types, TY_ENUM, ts, tag_name);
        c->syms[ts]->is_pub = is_pub;
        c->syms[ts]->link_sym = s;
        sym = c->syms[s];
        sym->link_sym = ts;
    }
    if (sk == SYM_FN) {
        // A sink (an @fmt parameter) needs std.fmt for the holes of the f-strings passed to it.
        FnExtra fe = ast_fn(ast, decl);
        u32 np = ast_list_count(ast, fe.params);
        for (u32 i = 0; i < np; i++) {
            u32 item = ast_list_items(ast, fe.params)[i];
            if (ast->kind[item] == N_ATTRS && attr_list_find(c, ast->a[item], "fmt")) {
                c->modules[mod]->uses_fmt = true;
                fmt_load(c);
            }
        }
        u16 f = ast->flags[decl];
        sym->fn_kind = (f & NF_KERNEL) ? FK_KERNEL : (f & NF_VERTEX) ? FK_VERTEX : (f & NF_FRAGMENT) ? FK_FRAGMENT
                     : (f & (NF_SPMD | NF_EXTERN_SPIRV)) ? FK_SPMD : FK_FN;
        sym->is_extern = (f & (NF_EXTERN_C | NF_EXTERN_SPIRV)) != 0;
        if ((f & NF_EXTERN_C) && ast_fn(ast, decl).body) {   // a callback: Lane code with C's convention
            sym->is_extern = 0;
            sym->c_abi = 1;
        }
        u32 b = attr_list_find(c, attrs, "builtin");
        if (b) {
            u32 args = ast->a[b];
            if (ast_list_count(ast, args) == 1 && ast->kind[ast_list_items(ast, args)[0]] == N_STRING) {
                Str lit = node_str(c, ast_list_items(ast, args)[0]);
                Str inner = { lit.ptr + 1, lit.len - 2 };
                sym->builtin = builtin_by_qualified_name(inner);
                if (!sym->builtin) {
                    error_at(c, b, DIAG_BAD_BUILTIN, "unknown builtin \"%.*s\"", (int)inner.len, inner.ptr);
                }
            } else {
                error_at(c, b, DIAG_BAD_BUILTIN, "@builtin takes one string: @builtin(\"name\")");
            }
        } else if (!sym->is_extern && !ast_fn(ast, decl).body) {
            error_at(c, decl, DIAG_NEEDS_BODY, "function '%.*s' needs a body", (int)name.len, name.ptr);
        }
        u32 ex = attr_list_find(c, attrs, "export");
        if (ex) {
            if (sym->fn_kind != FK_FN || sym->is_extern || sym->c_abi || !(f & NF_PUB)) {
                error_at(c, ex, DIAG_BAD_LINK, "@export is for pub fn functions with Lane's convention");
            } else if (ast_list_count(ast, ast->a[ex]) != 0) {
                error_at(c, ex, DIAG_BAD_LINK, "@export takes no arguments: the function's name is the export's");
            } else {
                sym->exported = 1;
            }
        }
        u32 lk = attr_list_find(c, attrs, "link");
        if (lk) {
            u32 args = ast->a[lk];
            if (!(f & NF_EXTERN_C) || sym->c_abi) {
                error_at(c, lk, DIAG_BAD_LINK, "@link is for extern \"C\" functions without a body");
            } else if (ast_list_count(ast, args) == 1 && ast->kind[ast_list_items(ast, args)[0]] == N_STRING) {
                Str lit = node_str(c, ast_list_items(ast, args)[0]);
                sym->link = (Str){ lit.ptr + 1, lit.len - 2 };
                bool ok = sym->link.len > 0 && sym->link.len < 64;
                for (i64 i = 0; i < sym->link.len; i++) {
                    char ch = sym->link.ptr[i];
                    ok &= (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.';
                }
                if (!ok) error_at(c, lk, DIAG_BAD_LINK, "@link names a library: letters, digits, '_', '-' and '.', like @link(\"vulkan-1\")");
            } else {
                error_at(c, lk, DIAG_BAD_LINK, "@link takes one string, the library: @link(\"vulkan-1\")");
            }
        }
    }

    Module *m = c->modules[mod];
    GROW(c, m->syms, m->sym_count, m->sym_cap);
    m->syms[m->sym_count++] = s;
    if (sk == SYM_TEST) return;
    if (module_lookup(c, m, name)) {
        error_at(c, decl, DIAG_DUPLICATE_DECL, "'%.*s' is already declared in this module", (int)name.len, name.ptr);
        return;
    }
    module_table_insert(c, m, s);
}

static void collect_module(Checker *c, u32 mod) {
    Module *m = c->modules[mod];
    m->state = MOD_COLLECTING;
    if (!m->broken) {
        for (u32 u = 0; u < m->unit_count; u++) {
            SavedCtx saved = ctx_enter(c, mod, u);
            Ast *ast = cur_ast(c);
            u32 decls = ast->a[ast->root];
            u32 n = ast_list_count(ast, decls);
            for (u32 i = 0; i < n; i++) collect_decl(c, mod, u, ast_list_items(ast, decls)[i]);
            ctx_leave(c, saved);
        }
    }
    m->state = MOD_READY;
}

// ---------------------------------------------------------------------------
// Constants

static i64 const_wrap(i64 v, u32 bits, bool is_signed) {
    if (bits >= 64) return v;
    u64 mask = (1ull << bits) - 1;
    u64 x = (u64)v & mask;
    if (is_signed && (x >> (bits - 1)) & 1) x |= ~mask;
    return (i64)x;
}

// Does a constant integer fit in an integer type of `bits`/`is_signed`?
static bool const_fits(ConstVal v, u32 bits, bool is_signed) {
    if (v.big) return !is_signed && bits == 64;
    if (is_signed) {
        if (bits >= 64) return true;
        i64 lo = -(i64)(1ull << (bits - 1)), hi = (i64)(1ull << (bits - 1)) - 1;
        return v.i >= lo && v.i <= hi;
    }
    if (v.i < 0) return false;
    return bits >= 64 || (u64)v.i < (1ull << bits);
}

// A scalar constant (integer, bool, enum or packed struct) from its bytes.
static i64 const_from_bytes(Types *t, Symbol **syms, TypeId type, const u8 *b) {
    const Type *ty = type_get(t, type);
    if (ty->kind == TY_ENUM || ty->kind == TY_PACKED) return const_from_bytes(t, syms, syms[ty->decl]->backing, b);
    if (ty->kind == TY_BOOL) return b[0] != 0;
    u32 bits = ty->bits;
    u64 v = 0;
    memcpy(&v, b, bits <= 8 ? 1 : bits <= 16 ? 2 : bits <= 32 ? 4 : 8);
    return const_wrap((i64)v, bits, (ty->flags & TF_SIGNED) != 0);
}

static void const_print(ConstVal v, char *buf, size_t size) {
    if (v.kind == CV_BOOL) snprintf(buf, size, "%s", v.i ? "true" : "false");
    else if (v.big) snprintf(buf, size, "%llu", (unsigned long long)v.i);
    else snprintf(buf, size, "%lld", (long long)v.i);
}

// ---------------------------------------------------------------------------
// Layout (scalar block layout: natural alignment, identical on CPU and GPU)

static void resolve_symbol(Checker *c, u32 sym);

static void type_layout_decl(Checker *c, Symbol *s, Type ty, u64 *size, u64 *align);

static void type_layout(Checker *c, TypeId id, u64 *size, u64 *align) {
    Types *t = &c->types;
    const Type ty = *type_get(t, id);
    switch ((TypeKind)ty.kind) {
    case TY_BOOL: *size = 1; *align = 1; return;
    case TY_INT: {
        u64 bytes = ty.bits <= 8 ? 1 : ty.bits <= 16 ? 2 : ty.bits <= 32 ? 4 : 8;
        *size = bytes; *align = bytes; return;
    }
    case TY_FLOAT: *size = ty.bits / 8; *align = ty.bits / 8; return;
    case TY_VECTOR: case TY_MATRIX: {
        u64 es, ea;
        type_layout(c, ty.elem, &es, &ea);
        u64 n = ty.kind == TY_MATRIX ? ty.count * ty.bits : ty.count;
        *size = es * n; *align = ea; return;
    }
    case TY_ARRAY: {
        u64 es, ea;
        type_layout(c, ty.elem, &es, &ea);
        *size = es * ty.count; *align = ea; return;
    }
    case TY_SLICE: *size = 16; *align = 8; return;
    case TY_PTR: case TY_FNPTR: *size = 8; *align = 8; return;
    case TY_TEXTURE: case TY_SAMPLER: *size = 4; *align = 4; return;   // heap indices
    case TY_ACCEL: *size = 8; *align = 8; return;
    case TY_TUPLE: {
        u64 off = 0, al = 1;
        u32 n = type_tuple_count(t, id);
        for (u32 i = 0; i < n; i++) {
            u64 s, a;
            type_layout(c, type_tuple_elem(t, id, i), &s, &a);
            off = (off + a - 1) & ~(a - 1);
            off += s;
            if (a > al) al = a;
        }
        *size = (off + al - 1) & ~(al - 1); *align = al; return;
    }
    case TY_STRUCT: case TY_PACKED: case TY_ENUM: case TY_RESOURCES: case TY_UNION: {
        Symbol *s = c->syms[ty.decl];
        if (s->layout_state == RES_DONE && s->state == RES_DONE) { *size = s->size; *align = s->align; return; }
        // A first layout (rare after checking) takes the lock: code generation's threads size types too
        // (native_par.c), and resolving or laying out a declaration writes it. Recursive: a layout
        // lays out its fields.
        static CRITICAL_SECTION lock;
        static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
        BOOL pending;
        if (InitOnceBeginInitialize(&once, 0, &pending, NULL) && pending) {
            InitializeCriticalSection(&lock);
            InitOnceComplete(&once, 0, NULL);
        }
        EnterCriticalSection(&lock);
        type_layout_decl(c, s, ty, size, align);
        LeaveCriticalSection(&lock);
        return;
    }
    default:
        *size = 0; *align = 1;
        return;
    }
}

static void type_layout_decl(Checker *c, Symbol *s, Type ty, u64 *size, u64 *align) {
    {
        resolve_symbol(c, ty.decl);
        if (s->layout_state == RES_DONE) { *size = s->size; *align = s->align; return; }
        if (s->layout_state == RES_ACTIVE) {
            SavedCtx saved = ctx_enter(c, s->module, s->unit);
            error_at(c, s->node, DIAG_RECURSIVE_DEF,
                     "'%.*s' contains itself by value, so its size is infinite; use a pointer",
                     (int)s->name.len, s->name.ptr);
            ctx_leave(c, saved);
            s->layout_state = RES_DONE;
            s->size = 0; s->align = 1;
            *size = 0; *align = 1;
            return;
        }
        s->layout_state = RES_ACTIVE;
        u64 sz = 0, al = 1;
        if (ty.kind == TY_PACKED || ty.kind == TY_ENUM) {
            type_layout(c, s->backing, &sz, &al);
        } else if (ty.kind == TY_UNION) {
            // The tag, then every variant's payload at one offset: after the tag, at the
            // largest payload alignment. Identical on the CPU and the GPU.
            type_layout(c, s->backing, &sz, &al);
            u64 ps = 0, pa = 1;
            for (u32 i = 0; i < s->field_count; i++) {
                if (!s->fields[i].type || s->fields[i].type == c->types.t_void) continue;
                u64 fs, fa;
                type_layout(c, s->fields[i].type, &fs, &fa);
                if (fs > ps) ps = fs;
                if (fa > pa) pa = fa;
            }
            u64 off = (sz + pa - 1) & ~(pa - 1);
            for (u32 i = 0; i < s->field_count; i++) s->fields[i].offset = off;
            if (pa > al) al = pa;
            sz = off + ps;
            sz = (sz + al - 1) & ~(al - 1);
        } else {
            for (u32 i = 0; i < s->field_count; i++) {
                u64 fs, fa;
                type_layout(c, s->fields[i].type, &fs, &fa);
                sz = (sz + fa - 1) & ~(fa - 1);
                s->fields[i].offset = sz;
                sz += fs;
                if (fa > al) al = fa;
            }
            sz = (sz + al - 1) & ~(al - 1);
        }
        s->size = sz; s->align = al;
        MemoryBarrier();   // (size and align before the state other threads read without the lock)
        s->layout_state = RES_DONE;
        *size = sz; *align = al;
        return;
    }
}

static u64 type_size(Checker *c, TypeId id) {
    u64 s, a;
    type_layout(c, id, &s, &a);
    return s;
}

// A tagged union's value as plain storage: [size / align]uN, N the alignment
// in bits. Lowering and the backends move union values as these words.
static TypeId union_storage(Checker *c, TypeId id) {
    u64 size, align;
    type_layout(c, id, &size, &align);
    if (!align) align = 1;
    return type_array(&c->types, type_int(&c->types, (u32)align * 8, false), size / align);
}

// Byte offset of element i of a tuple.
static u64 tuple_offset(Checker *c, TypeId id, u32 index) {
    u64 off = 0;
    for (u32 i = 0; i <= index; i++) {
        u64 s, a;
        type_layout(c, type_tuple_elem(&c->types, id, i), &s, &a);
        off = (off + a - 1) & ~(a - 1);
        if (i == index) return off;
        off += s;
    }
    return off;
}

// Width in bits for bitcast: scalars, vectors, enums and packed structs.
static u32 type_bit_width(Checker *c, TypeId id) {
    Types *t = &c->types;
    const Type ty = *type_get(t, id);
    switch ((TypeKind)ty.kind) {
    case TY_INT: case TY_FLOAT: return ty.bits;
    case TY_BOOL: return 1;
    case TY_VECTOR: return type_bit_width(c, ty.elem) * (u32)ty.count;
    case TY_ENUM: case TY_PACKED:
        resolve_symbol(c, ty.decl);
        return type_bit_width(c, c->syms[ty.decl]->backing);
    case TY_TEXTURE: case TY_SAMPLER: return 32;   // an index into the descriptor heap
    case TY_ACCEL: return 64;   // (std.gpu makes one from the API's handle: gpu.scene)
    case TY_FNPTR: return 64;   // a code address (std.lib turns an export's into a function value)
    default: return 0;
    }
}
