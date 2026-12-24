// ir.c: the intermediate representation.
//
// A function is a list of basic blocks in SSA form. Every instruction defines
// at most one value, which is either uniform (one value for the gang) or
// varying (one value per lane). A uniform operand of a varying instruction
// is broadcast implicitly, so the IR has no broadcast instruction.
//
// Masks are ordinary values. SPMD code carries its execution mask as a
// varying bool; memory and cross-lane instructions take it as an operand, and
// a varying `if` becomes straight-line code under two masks with no branch.
// Nothing here depends on lane_count: it is an instruction (LANE_COUNT), so
// one IR serves every target.
//
// SSA is built on the fly during lowering (Braun et al., "Simple and
// Efficient Construction of Static Single Assignment Form", CC 2013):
// variables are read and written per block, phis are created on demand, and
// trivial phis are removed when the function is finished.

typedef u32 IrValue;   // instruction index; 0 = none

// Operand formats: a b c = value operands, l = value list, k = constant,
// i = number, w = bit width, B / C = block targets, F = function,
// S = symbol, G = global, M = math function, R = reduction, P = builtin.
#define LANE_IR_OPS(X) \
    X(NOP,             "nop",             "")    \
    X(CONST,           "const",           "k")   \
    X(UNDEF,           "undef",           "")    \
    X(PARAM,           "param",           "i")   \
    X(ENTRY_MASK,      "entry_mask",      "")    \
    X(LANE_ID,         "lane_id",         "")    \
    X(LANE_COUNT,      "lane_count",      "")    \
    X(GLOBAL_ID,       "global_id",       "")    \
    X(LOCAL_ID,        "local_id",        "")    \
    X(GROUP_ID,        "group_id",        "")    \
    X(GROUP_COUNT,     "group_count",     "")    \
    X(SUBGROUP_ID,     "subgroup_id",     "")    \
    X(STAGE_IN,        "stage_in",        "i")   /* a stage's built-in input: BV_VERTEX_ID ... */ \
    X(DEMOTE,          "demote",          "a")   /* fragment: the lanes in mask `a` become helpers (discard) */ \
    X(ADD,             "add",             "ab")  \
    X(SUB,             "sub",             "ab")  \
    X(MUL,             "mul",             "ab")  \
    X(DIV,             "div",             "ab")  \
    X(REM,             "rem",             "ab")  \
    X(SAT_ADD,         "sat_add",         "ab")  \
    X(SAT_SUB,         "sat_sub",         "ab")  \
    X(SAT_MUL,         "sat_mul",         "ab")  \
    X(AND,             "and",             "ab")  \
    X(OR,              "or",              "ab")  \
    X(XOR,             "xor",             "ab")  \
    X(SHL,             "shl",             "ab")  \
    X(SHR,             "shr",             "ab")  \
    X(NEG,             "neg",             "a")   \
    X(NOT,             "not",             "a")   \
    X(EQ,              "eq",              "ab")  \
    X(NE,              "ne",              "ab")  \
    X(LT,              "lt",              "ab")  \
    X(LE,              "le",              "ab")  \
    X(GT,              "gt",              "ab")  \
    X(GE,              "ge",              "ab")  \
    X(MATMUL,          "matmul",          "ab")  \
    X(CONVERT,         "convert",         "ai")  /* imm: CONV_* */ \
    X(BITCAST,         "bitcast",         "a")   \
    X(SPLAT,           "splat",           "a")   \
    X(BITS_GET,        "bits_get",        "abw") /* value, offset; width */ \
    X(BITS_SET,        "bits_set",        "abcw")/* base, value, offset; width */ \
    X(CONCAT,          "concat",          "l")   /* high part first */ \
    X(EXTRACT,         "extract",         "ai")  /* aggregate; member index */ \
    X(INSERT,          "insert",          "abi") /* aggregate, member; index */ \
    X(EXTRACT_DYN,     "extract_dyn",     "ab")  /* array or vector, index */ \
    X(INSERT_DYN,      "insert_dyn",      "abc") /* array or vector, index, member */ \
    X(MAKE,            "make",            "l")   /* members in order */ \
    X(SWIZZLE,         "swizzle",         "ai")  /* vector; imm: count | index << (4 + 2i) */ \
    X(SELECT,          "select",          "abc") /* mask, if true, if false */ \
    X(SLICE_MAKE,      "slice_make",      "ab")  /* pointer, length */ \
    X(SLICE_PTR,       "slice_ptr",       "a")   \
    X(SLICE_LEN,       "slice_len",       "a")   \
    X(ELEM_ADDR,       "elem_addr",       "ab")  /* pointer, index */ \
    X(FIELD_ADDR,      "field_addr",      "ai")  /* pointer; byte offset */ \
    X(LOAD,            "load",            "ac")  /* address, mask; flags: access */ \
    X(STORE,           "store",           "abc") /* address, value, mask; flags: access */ \
    X(ALLOCA,          "alloca",          "")    /* memory for one value of the pointee type */ \
    X(GLOBAL_ADDR,     "global_addr",     "G")   \
    X(DATA_ADDR,       "data_addr",       "i")   /* offset in the module's constant data */ \
    X(SHARED_ADDR,     "shared_addr",     "i")   /* offset in workgroup memory */ \
    X(BOUNDS,          "bounds",          "abc") /* index, length, mask: traps when index >= length */ \
    X(MATH,            "math",            "Mabc")\
    X(ANY,             "any",             "ac")  \
    X(ALL,             "all",             "ac")  \
    X(NONE,            "none",            "ac")  \
    X(BALLOT,          "ballot",          "ac")  \
    X(REDUCE,          "reduce",          "Rac") \
    X(PREFIX_ADD,      "prefix_add",      "ac")  \
    X(BROADCAST_FIRST, "broadcast_first", "ac")  \
    X(EXTRACT_LANE,    "extract_lane",    "ab")  \
    X(SHUFFLE,         "shuffle",         "ab")  \
    X(ROTATE,          "rotate",          "ab")  \
    X(ACTIVE_COUNT,    "active_count",    "c")   \
    X(FIRST_ACTIVE,    "first_active",    "c")   \
    X(CALL,            "call",            "Flc") /* function, arguments, mask */ \
    X(CALL_EXTERN,     "call_extern",     "Sl")  \
    X(FN_ADDR,         "fn_addr",         "F")   /* a function as a value: its code (native), its index + 1 (interpreter) */ \
    X(EXTERN_ADDR,     "extern_addr",     "S")   /* an extern "C" function's address */ \
    X(CALL_PTR,        "call_ptr",        "al")  /* a Lane fn through a function value: target, arguments */ \
    X(CALL_C,          "call_c",          "al")  /* a C function through a pointer (Windows x64): target, arguments */ \
    X(DISPATCH,        "dispatch",        "Fal") /* kernel; the pool (*cpu.Pool); count, arguments */ \
    X(GPU_SPIRV,       "gpu_spirv",       "F")   /* the kernel's SPIR-V words: []const u32 */ \
    X(INTRINSIC,       "intrinsic",       "Plc") /* a texture builtin: arguments, mask */ \
    X(EXPECT,          "expect",          "ac")  \
    X(BARRIER,         "barrier",         "")    \
    X(ATOMIC,          "atomic",          "Aalc")/* address, values (1, or 2 for cas), mask; imm: ATOM_*; imm2: scope << 4 | order */ \
    X(PHI,             "phi",             "l")   /* one value per predecessor */ \
    X(JUMP,            "jump",            "B")   \
    X(BRANCH,          "branch",          "aBC") \
    X(RETURN,          "return",          "a")   \
    X(UNREACHABLE,     "unreachable",     "")

typedef enum IrOp {
#define X(id, name, fmt) IR_##id,
    LANE_IR_OPS(X)
#undef X
    IR_COUNT
} IrOp;

static const char *ir_op_names[IR_COUNT] = {
#define X(id, name, fmt) [IR_##id] = name,
    LANE_IR_OPS(X)
#undef X
};

static const char *ir_op_formats[IR_COUNT] = {
#define X(id, name, fmt) [IR_##id] = fmt,
    LANE_IR_OPS(X)
#undef X
};

enum { CONV_EXACT, CONV_TRUNC, CONV_SAT };
enum { ACC_SCALAR, ACC_CONTIGUOUS, ACC_GATHER };   // LOAD/STORE flags: the access pattern
enum { RED_ADD, RED_MIN, RED_MAX, RED_AND, RED_OR };

// IR_ATOMIC (ATOM_*, ASCOPE_*, AORDER_*: threads.c): one read-modify-write
// per lane that is on, in lane order on the CPU; each lane gets its old value.
static const char *ir_reduce_names[] = { "add", "min", "max", "and", "or" };

#define LANE_MATH(X) \
    X(ABS, "abs") X(SQRT, "sqrt") X(FLOOR, "floor") X(CEIL, "ceil") X(ROUND, "round") X(SIN, "sin") \
    X(COS, "cos") X(TAN, "tan") X(EXP, "exp") X(LOG, "log") X(POW, "pow") X(ATAN2, "atan2") X(MIN, "min") X(MAX, "max") X(CLAMP, "clamp") \
    X(FMA, "fma") X(DOT, "dot") X(CROSS, "cross") X(LENGTH, "length") X(NORMALIZE, "normalize") \
    X(POPCOUNT, "popcount") X(CLZ, "clz") X(CTZ, "ctz") X(BIT_REVERSE, "bit_reverse") \
    X(BYTE_SWAP, "byte_swap") X(ROTL, "rotl") X(ROTR, "rotr")

enum {
#define X(id, name) MATH_##id,
    LANE_MATH(X)
#undef X
    MATH_COUNT
};
static const char *ir_math_names[MATH_COUNT] = {
#define X(id, name) [MATH_##id] = name,
    LANE_MATH(X)
#undef X
};

typedef struct IrInst {
    u8      op;
    u8      varying;
    u8      flags;
    u8      removed;    // a trivial phi that was replaced
    u8      masked;     // runs under a partial mask: varying control flow, or after some lanes returned
    u8      partial;    // as masked, or in a loop lanes may have left: some lanes may be off here
    TypeId  type;       // result type; void when the instruction defines no value
    IrValue a, b, c;
    u32     imm, imm2;
    u32     list;       // index into extra: [count, v0, v1, ...]
    u32     node;       // source node in the function's unit, for messages
    u32     block;
} IrInst;

typedef struct IrBlock {
    u32 *insts;          // phis first
    u32  count, cap, phi_count;
    u32 *preds;
    u32  pred_count, pred_cap;
    u32 *inc_vars, *inc_phis;   // phis waiting for the block to be sealed
    u32  inc_count, inc_cap;
    bool sealed;
    // Structured control flow, recorded by lowering for SPIR-V: a block that
    // branches is a selection header (with its merge block) or a loop header
    // (with its merge and continue blocks). Blocks are stored + 1; 0 = none.
    u8   construct;
    u32  merge, cont;
} IrBlock;

enum { CONSTRUCT_NONE, CONSTRUCT_SELECTION, CONSTRUCT_LOOP };

typedef struct IrVar {
    TypeId type;
    u8     varying;
    u8     is_param;
    u32    decl;     // a named local: its declaring node (its token is the name); 0 for lowering's own
} IrVar;

// Debug info: an assignment to a named variable. It takes effect after
// instruction `after` of `block` (0: at the start of the block).
typedef struct IrVarWrite {
    u32     var;
    IrValue value;
    u32     block;
    IrValue after;
} IrVarWrite;

// Debug info: a local kept in memory (an array, or one whose address is taken).
typedef struct IrResident {
    u32     decl;    // the declaring node
    IrValue addr;    // its alloca
    u8      is_param;
} IrResident;

// What lowering decided about a statement, for lane explain.
enum {
    NOTE_VARYING_IF = 1,   // both sides run, each under its own mask
    NOTE_BRANCH,           // a uniform condition in SPMD code: a real branch
    NOTE_BRANCH_ANY,       // a real branch on any()/all()/none()
    NOTE_VARYING_LOOP,     // runs until every lane has finished
    NOTE_FOREACH,          // iterations split across lanes, tail masked
    NOTE_VARYING_RETURN,   // turns the returning lanes off
    NOTE_VARYING_BREAK,
    NOTE_VARYING_CONTINUE,
    NOTE_VARYING_SWITCH,   // every case runs under its own mask
};

typedef struct IrNote {
    u32 node;
    u8  kind;
} IrNote;

typedef struct IrFunc {
    Str      name;
    u32      sym;            // the declaration (UINT32_MAX for initializers)
    u32      instance;       // generic instance id + 1, or 0
    u8       kind;           // FK_*
    bool     is_test, is_init, is_comptime, built, broken;
    bool     is_simt;        // a GPU copy (f->simt of the masked function)
    bool     outside;        // used as a value or exported: code that is not the x86 backend's (C, LLVM) may call it
    bool     lanes_leave;    // lanes leave a loop before others: a varying condition, break, or return in it
    bool     continue_lost;  // masks do not bring lanes that continued back: an inner loop, or a break or
                             // return of all lanes, follows (branches do: the two answers differ)
    struct VoteUndo *votes;  // a GPU copy: what simt.c changed to drop its needless votes
    u32      module, unit;
    TypeId   ret;
    u8       ret_varying;
    TypeId  *param_types;
    u8      *param_varying;
    u32      param_count;
    u32      grid_dims, group[3];
    u64      shared_size;    // workgroup memory, bytes
    struct IrFunc *simt;     // a kernel's GPU copy: varying control flow as branches (lower.c)
    const u32 *spv_words;    // kernels: SPIR-V for gpu.spirv, at spv_lanes lanes (made once)
    u32      spv_count, spv_lanes;
    u32      spv_data_at;    // native builds: where those words are in the module's data, + 1

    IrInst  *insts;          // insts[0] is unused, so 0 means "no value"
    u32      inst_count, inst_cap;
    IrBlock *blocks;
    u32      block_count, block_cap;
    u64     *consts;
    u32      const_count, const_cap;
    u32     *extra;
    u32      extra_count, extra_cap;
    IrVar   *vars;
    u32      var_count, var_cap;

    u32      prologue;       // instructions at the start of block 0 (undefs, allocas)
    IrNote  *notes;
    u32      note_count, note_cap;
    u64     *def_keys;       // SSA construction: (block, var) -> value
    u32     *def_vals;
    u32      def_count, def_cap;
    IrVarWrite *var_writes;  // debug info: assignments to named locals, in order
    u32      var_write_count, var_write_cap;
    IrResident *residents;   // debug info: named locals in memory
    u32      resident_count, resident_cap;
} IrFunc;

typedef struct IrGlobal {
    u32    sym;
    TypeId type;
    u32    init;             // initializer function + 1, or 0 when the value is a known constant
    u64    offset;           // in the interpreter's global memory
} IrGlobal;

typedef struct IrOldData { u8 *bytes; u64 size; } IrOldData;

typedef struct IrModule {
    Arena    *arena;
    IrFunc  **fns;
    u32       fn_count, fn_cap;
    IrGlobal *globals;
    u32       global_count, global_cap;
    u8       *data;          // constant data: string literals
    u64       data_size, data_cap;
    IrOldData old_data[48];  // the blocks data outgrew: still readable, constants may point into them
    u32       old_data_count;
    u32      *fn_map;        // ir_fn_for's table: function index + 1 by (sym, instance), open addressing
    u32       fn_map_cap, fn_map_count;
} IrModule;

// ---------------------------------------------------------------------------
// Half-precision formats, with round-to-nearest-even

static u16 f32_to_f16(float f) {
    u32 x;
    memcpy(&x, &f, 4);
    u32 sign = (x >> 16) & 0x8000;
    u32 e8 = (x >> 23) & 0xff;
    u32 mant = x & 0x7fffff;
    if (e8 == 0xff) return (u16)(sign | 0x7c00 | (mant ? 0x200 : 0));
    i32 exp = (i32)e8 - 127 + 15;
    if (exp >= 31) return (u16)(sign | 0x7c00);
    if (exp <= 0) {
        if (exp < -10) return (u16)sign;
        mant |= 0x800000;
        u32 shift = (u32)(14 - exp);
        u32 h = mant >> shift;
        u32 rem = mant & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1))) h++;
        return (u16)(sign | h);
    }
    u32 h = sign | ((u32)exp << 10) | (mant >> 13);
    u32 rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;   // a carry into the exponent is still right
    return (u16)h;
}

static float f16_to_f32(u16 h) {
    u32 sign = (u32)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, x;
    if (exp == 0) {
        if (!mant) {
            x = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            x = sign | (exp << 23) | ((mant & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000 | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static u16 f32_to_bf16(float f) {
    u32 x;
    memcpy(&x, &f, 4);
    if ((x & 0x7fffffff) > 0x7f800000) return (u16)((x >> 16) | 0x40);
    x += 0x7fff + ((x >> 16) & 1);
    return (u16)(x >> 16);
}

static float bf16_to_f32(u16 b) {
    u32 x = (u32)b << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

#define IR_GROW(arena, arr, count, cap, extra_items) do { \
        if ((count) + (extra_items) > (cap)) { \
            u32 nc_ = (cap) ? (cap) * 2 : 16; \
            while (nc_ < (count) + (extra_items)) nc_ *= 2; \
            void *n_ = arena_push((arena), sizeof(*(arr)) * (u64)nc_, 16); \
            if (count) memcpy(n_, (arr), sizeof(*(arr)) * (count)); \
            *(void **)&(arr) = n_; \
            (cap) = nc_; \
        } \
    } while (0)

static IrFunc *ir_new_func(IrModule *m, Str name) {
    IrFunc *f = arena_item(m->arena, IrFunc);
    f->name = name;
    f->sym = UINT32_MAX;
    IR_GROW(m->arena, f->insts, f->inst_count, f->inst_cap, 1);
    f->inst_count = 1;
    IR_GROW(m->arena, f->consts, f->const_count, f->const_cap, 1);
    f->const_count = 1;
    IR_GROW(m->arena, f->extra, f->extra_count, f->extra_cap, 1);
    f->extra[0] = 0;
    f->extra_count = 1;
    IR_GROW(m->arena, m->fns, m->fn_count, m->fn_cap, 1);
    m->fns[m->fn_count++] = f;
    return f;
}

static u32 ir_new_block(IrModule *m, IrFunc *f) {
    IR_GROW(m->arena, f->blocks, f->block_count, f->block_cap, 1);
    memset(&f->blocks[f->block_count], 0, sizeof(IrBlock));
    return f->block_count++;
}

static u32 ir_new_var(IrModule *m, IrFunc *f, TypeId type, bool varying) {
    IR_GROW(m->arena, f->vars, f->var_count, f->var_cap, 1);
    f->vars[f->var_count] = (IrVar){ type, varying, 0, 0 };
    return f->var_count++;
}

static u32 ir_const_index(IrModule *m, IrFunc *f, u64 bits) {
    IR_GROW(m->arena, f->consts, f->const_count, f->const_cap, 1);
    f->consts[f->const_count] = bits;
    return f->const_count++;
}

static u32 ir_list(IrModule *m, IrFunc *f, const IrValue *vals, u32 n) {
    IR_GROW(m->arena, f->extra, f->extra_count, f->extra_cap, n + 1);
    u32 at = f->extra_count;
    f->extra[at] = n;
    if (n) memcpy(&f->extra[at + 1], vals, sizeof(u32) * n);
    f->extra_count += n + 1;
    return at;
}

static u32 ir_list_count(const IrFunc *f, u32 list) { return list ? f->extra[list] : 0; }
static u32 *ir_list_items(const IrFunc *f, u32 list) { return &f->extra[list + 1]; }

#define RAYS_ON_CPU "cpu.dispatch of '%.*s', which traces rays: only the GPU does that (gpu.dispatch)"

static bool ir_traces_from(const IrModule *m, u32 fi, u8 *seen) {
    if (seen[fi]) return false;
    seen[fi] = 1;
    const IrFunc *f = m->fns[fi];
    for (u32 i = 1; i < f->inst_count; i++) {
        const IrInst *in = &f->insts[i];
        if (in->op == IR_INTRINSIC && builtin_traces(in->imm)) return true;
        if (in->op == IR_CALL && ir_traces_from(m, in->imm, seen)) return true;
    }
    return false;
}

// Whether function fi, or one it calls, traces rays: a kernel that does runs on the GPU only.
static bool ir_traces(const IrModule *m, u32 fi) {
    u8 *seen = calloc(m->fn_count, 1);
    bool yes = seen && ir_traces_from(m, fi, seen);
    free(seen);
    return yes;
}

// Appends an instruction to a block. Phis go to the front, after other phis.
static IrValue ir_add(IrModule *m, IrFunc *f, u32 block, IrInst inst) {
    IR_GROW(m->arena, f->insts, f->inst_count, f->inst_cap, 1);
    IrValue id = f->inst_count++;
    inst.block = block;
    f->insts[id] = inst;
    IrBlock *b = &f->blocks[block];
    IR_GROW(m->arena, b->insts, b->count, b->cap, 1);
    if (inst.op == IR_PHI) {
        memmove(&b->insts[b->phi_count + 1], &b->insts[b->phi_count], sizeof(u32) * (b->count - b->phi_count));
        b->insts[b->phi_count++] = id;
    } else {
        b->insts[b->count] = id;
    }
    b->count++;
    return id;
}

// Adds an instruction to the start of the entry block, before anything that
// could use it: undefined values and frame memory.
static IrValue ir_add_entry(IrModule *m, IrFunc *f, IrInst inst) {
    IR_GROW(m->arena, f->insts, f->inst_count, f->inst_cap, 1);
    IrValue id = f->inst_count++;
    inst.block = 0;
    f->insts[id] = inst;
    IrBlock *b = &f->blocks[0];
    IR_GROW(m->arena, b->insts, b->count, b->cap, 1);
    u32 at = b->phi_count + f->prologue++;
    memmove(&b->insts[at + 1], &b->insts[at], sizeof(u32) * (b->count - at));
    b->insts[at] = id;
    b->count++;
    return id;
}

static void ir_add_pred(IrModule *m, IrFunc *f, u32 block, u32 pred) {
    IrBlock *b = &f->blocks[block];
    IR_GROW(m->arena, b->preds, b->pred_count, b->pred_cap, 1);
    b->preds[b->pred_count++] = pred;
}

static bool ir_terminated(IrFunc *f, u32 block) {
    IrBlock *b = &f->blocks[block];
    if (!b->count) return false;
    u8 op = f->insts[b->insts[b->count - 1]].op;
    return op == IR_JUMP || op == IR_BRANCH || op == IR_RETURN || op == IR_UNREACHABLE;
}

// ---------------------------------------------------------------------------
// SSA construction

static u64 ir_def_key(u32 block, u32 var) { return ((u64)(block + 1) << 32) | var; }

static void ir_write_var(IrModule *m, IrFunc *f, u32 var, u32 block, IrValue v) {
    if ((f->def_count + 1) * 2 > f->def_cap) {
        u32 cap = f->def_cap ? f->def_cap * 2 : 256;
        u64 *keys = arena_array(m->arena, u64, cap);
        u32 *vals = arena_array(m->arena, u32, cap);
        for (u32 i = 0; i < f->def_cap; i++) {
            if (!f->def_keys[i]) continue;
            u32 j = (u32)(hash_mix(0, f->def_keys[i]) & (cap - 1));
            while (keys[j]) j = (j + 1) & (cap - 1);
            keys[j] = f->def_keys[i];
            vals[j] = f->def_vals[i];
        }
        f->def_keys = keys;
        f->def_vals = vals;
        f->def_cap = cap;
    }
    u64 key = ir_def_key(block, var);
    u32 j = (u32)(hash_mix(0, key) & (f->def_cap - 1));
    while (f->def_keys[j] && f->def_keys[j] != key) j = (j + 1) & (f->def_cap - 1);
    if (!f->def_keys[j]) f->def_count++;
    f->def_keys[j] = key;
    f->def_vals[j] = v;
}

static IrValue ir_lookup_var(IrFunc *f, u32 var, u32 block) {
    if (!f->def_cap) return 0;
    u64 key = ir_def_key(block, var);
    u32 j = (u32)(hash_mix(0, key) & (f->def_cap - 1));
    while (f->def_keys[j]) {
        if (f->def_keys[j] == key) return f->def_vals[j];
        j = (j + 1) & (f->def_cap - 1);
    }
    return 0;
}

static IrValue ir_read_var(IrModule *m, IrFunc *f, u32 var, u32 block);

// Records an assignment to a named local for debug info (SSA construction's
// own writes, for phis, are not assignments and are not recorded).
static void ir_record_var_write(IrModule *m, IrFunc *f, u32 var, u32 block, IrValue v) {
    if (!f->vars[var].decl) return;
    IR_GROW(m->arena, f->var_writes, f->var_write_count, f->var_write_cap, 1);
    IrBlock *b = &f->blocks[block];
    f->var_writes[f->var_write_count++] = (IrVarWrite){ var, v, block, b->count ? b->insts[b->count - 1] : 0 };
}

static IrValue ir_undef(IrModule *m, IrFunc *f, TypeId type) {
    return ir_add_entry(m, f, (IrInst){ .op = IR_UNDEF, .type = type });
}

static IrValue ir_new_phi(IrModule *m, IrFunc *f, u32 var, u32 block) {
    IrVar *v = &f->vars[var];
    return ir_add(m, f, block, (IrInst){ .op = IR_PHI, .type = v->type, .varying = v->varying, .imm = var });
}

static void ir_add_phi_operands(IrModule *m, IrFunc *f, u32 var, IrValue phi) {
    u32 block = f->insts[phi].block;
    u32 n = f->blocks[block].pred_count;
    IrValue ops[256];
    IrValue *vals = n <= 256 ? ops : arena_array(m->arena, IrValue, n);
    for (u32 i = 0; i < n; i++) vals[i] = ir_read_var(m, f, var, f->blocks[block].preds[i]);
    f->insts[phi].list = ir_list(m, f, vals, n);
}

static IrValue ir_read_var(IrModule *m, IrFunc *f, u32 var, u32 block) {
    IrValue v = ir_lookup_var(f, var, block);
    if (v) return v;
    IrBlock *b = &f->blocks[block];
    if (!b->sealed) {
        v = ir_new_phi(m, f, var, block);
        b = &f->blocks[block];
        if (b->inc_count == b->inc_cap) {
            u32 cap = b->inc_cap ? b->inc_cap * 2 : 8;
            u32 *nv = arena_array(m->arena, u32, cap), *np = arena_array(m->arena, u32, cap);
            if (b->inc_count) {
                memcpy(nv, b->inc_vars, sizeof(u32) * b->inc_count);
                memcpy(np, b->inc_phis, sizeof(u32) * b->inc_count);
            }
            b->inc_vars = nv;
            b->inc_phis = np;
            b->inc_cap = cap;
        }
        b->inc_vars[b->inc_count] = var;
        b->inc_phis[b->inc_count] = v;
        b->inc_count++;
    } else if (b->pred_count == 0) {
        v = ir_undef(m, f, f->vars[var].type);
    } else if (b->pred_count == 1) {
        v = ir_read_var(m, f, var, b->preds[0]);
    } else {
        v = ir_new_phi(m, f, var, block);
        ir_write_var(m, f, var, block, v);   // breaks cycles through loops
        ir_add_phi_operands(m, f, var, v);
    }
    ir_write_var(m, f, var, block, v);
    return v;
}

// All predecessors of the block are known: complete its pending phis.
static void ir_seal(IrModule *m, IrFunc *f, u32 block) {
    IrBlock *b = &f->blocks[block];
    if (b->sealed) return;
    b->sealed = true;
    for (u32 i = 0; i < f->blocks[block].inc_count; i++) {
        ir_add_phi_operands(m, f, f->blocks[block].inc_vars[i], f->blocks[block].inc_phis[i]);
    }
    f->blocks[block].inc_count = 0;
}

// Removes phis whose operands are all the same value (or the phi itself),
// then rewrites every operand to the value that replaced it.
static void ir_finish(IrModule *m, IrFunc *f) {
    u32 phis = 0;   // (each may become an undef, a new instruction)
    for (u32 bi = 0; bi < f->block_count; bi++) phis += f->blocks[bi].phi_count;
    u32 *fwd = arena_array(m->arena, u32, f->inst_count + phis + 1);
    bool changed = true;
    while (changed) {
        changed = false;
        for (u32 bi = 0; bi < f->block_count; bi++) {
            IrBlock *b = &f->blocks[bi];
            for (u32 i = 0; i < b->phi_count; i++) {
                IrValue p = b->insts[i];
                if (f->insts[p].removed) continue;
                IrValue same = 0;
                bool trivial = true;
                u32 n = ir_list_count(f, f->insts[p].list);
                for (u32 k = 0; k < n; k++) {
                    IrValue o = ir_list_items(f, f->insts[p].list)[k];
                    while (fwd[o]) o = fwd[o];
                    if (o == p || o == same) continue;
                    if (same) { trivial = false; break; }
                    same = o;
                }
                if (!trivial) continue;
                if (!same) same = ir_undef(m, f, f->insts[p].type);
                fwd[p] = same;
                f->insts[p].removed = 1;
                changed = true;
            }
        }
    }
    for (IrValue v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        IrValue *ops[3] = { &in->a, &in->b, &in->c };
        const char *fmt = ir_op_formats[in->op];
        for (u32 k = 0; k < 3; k++) {
            if (!strchr(fmt, 'a' + (int)k)) continue;
            while (*ops[k] && fwd[*ops[k]]) *ops[k] = fwd[*ops[k]];
        }
        if (strchr(fmt, 'l') && in->list) {
            u32 n = ir_list_count(f, in->list);
            u32 *items = ir_list_items(f, in->list);
            for (u32 k = 0; k < n; k++) while (fwd[items[k]]) items[k] = fwd[items[k]];
        }
    }
    for (u32 i = 0; i < f->var_write_count; i++) {
        IrVarWrite *w = &f->var_writes[i];
        while (w->value && fwd[w->value]) w->value = fwd[w->value];
        if (w->after && f->insts[w->after].removed) w->after = 0;   // after the phis: the start of the block
    }
    for (u32 bi = 0; bi < f->block_count; bi++) {
        IrBlock *b = &f->blocks[bi];
        u32 w = 0, phis = 0;
        for (u32 i = 0; i < b->count; i++) {
            IrValue v = b->insts[i];
            if (f->insts[v].removed) continue;
            if (f->insts[v].op == IR_PHI) phis++;
            b->insts[w++] = v;
        }
        b->count = w;
        b->phi_count = phis;
    }
}

// ---------------------------------------------------------------------------
// Printing

static void ir_print_const(FILE *out, Checker *c, TypeId type, u64 bits) {
    Types *t = &c->types;
    const Type *ty = type_get(t, type);
    switch ((TypeKind)ty->kind) {
    case TY_BOOL: fputs(bits ? "true" : "false", out); return;
    case TY_FLOAT:
        if (ty->bits == 64) { double d; memcpy(&d, &bits, 8); fprintf(out, "%.17g", d); }
        else { float x; u32 b32 = (u32)bits; memcpy(&x, &b32, 4); fprintf(out, "%.9g", (double)x); }
        return;
    case TY_INT:
        if (ty->flags & TF_SIGNED) fprintf(out, "%lld", (long long)bits);
        else fprintf(out, "%llu", (unsigned long long)bits);
        return;
    default:
        fprintf(out, "0x%llx", (unsigned long long)bits);
        return;
    }
}

static void ir_print_func(FILE *out, Checker *c, IrModule *m, IrFunc *f) {
    char tn[128];
    static const char *kinds[] = { "fn", "spmd fn", "kernel" };
    fprintf(out, "%s %.*s(", f->is_test ? "test" : f->is_init ? "init" : kinds[f->kind], (int)f->name.len, f->name.ptr);
    for (u32 i = 0; i < f->param_count; i++) {
        fprintf(out, "%s%s%s", i ? ", " : "", f->kind != FK_FN ? (f->param_varying[i] ? "varying " : "uniform ") : "",
                TN(c, f->param_types[i], tn));
    }
    fputs(")", out);
    if (f->ret && f->ret != c->types.t_void) {
        fprintf(out, " -> %s%s", f->kind != FK_FN ? (f->ret_varying ? "varying " : "uniform ") : "", TN(c, f->ret, tn));
    }
    fputs(" {\n", out);
    for (u32 bi = 0; bi < f->block_count; bi++) {
        IrBlock *b = &f->blocks[bi];
        if (bi && !b->pred_count) continue;   // unreachable
        fprintf(out, "b%u:", bi);
        if (b->construct == CONSTRUCT_SELECTION) fprintf(out, "   ; selection, merge b%u", b->merge - 1);
        if (b->construct == CONSTRUCT_LOOP) fprintf(out, "   ; loop, merge b%u, continue b%u", b->merge - 1, b->cont - 1);
        if (b->pred_count) {
            fputs("   ; preds", out);
            for (u32 i = 0; i < b->pred_count; i++) fprintf(out, " b%u", b->preds[i]);
        }
        fputc('\n', out);
        for (u32 i = 0; i < b->count; i++) {
            IrValue v = b->insts[i];
            IrInst *in = &f->insts[v];
            fputs("    ", out);
            bool has_value = in->type && in->type != c->types.t_void;
            if (has_value) fprintf(out, "%%%u = ", v);
            fputs(ir_op_names[in->op], out);
            if (in->varying) fputs(".v", out);
            if (in->op == IR_LOAD || in->op == IR_STORE) {
                static const char *acc[] = { "", ".contiguous", ".gather" };
                fputs(acc[in->flags], out);
            }
            if (has_value) fprintf(out, " %s", TN(c, in->type, tn));
            bool first = true;
            for (const char *p = ir_op_formats[in->op]; *p; p++) {
                IrValue opv = *p == 'a' ? in->a : *p == 'b' ? in->b : *p == 'c' ? in->c : 0;
                if ((*p == 'a' || *p == 'b' || *p == 'c') && !opv) continue;
                fputs(first ? " " : ", ", out);
                first = false;
                switch (*p) {
                case 'a': case 'b': case 'c':
                    if (*p == 'c' && in->op != IR_SELECT && in->op != IR_BITS_SET && in->op != IR_MATH &&
                        in->op != IR_INSERT_DYN) fputs("mask ", out);
                    fprintf(out, "%%%u", opv);
                    break;
                case 'k': ir_print_const(out, c, in->type, f->consts[in->imm]); break;
                case 'i': fprintf(out, "%u", in->imm); break;
                case 'w': fprintf(out, "width %u", in->imm); break;
                case 'B': fprintf(out, "b%u", in->imm); break;
                case 'C': fprintf(out, "b%u", in->imm2); break;
                case 'M': fputs(ir_math_names[in->imm], out); break;
                case 'R': fputs(ir_reduce_names[in->imm], out); break;
                case 'A': fputs(atomic_op_names[in->imm], out); break;
                case 'P': fputs(builtin_info[in->imm].name, out); break;
                case 'G': {
                    Symbol *s = c->syms[m->globals[in->imm].sym];
                    fprintf(out, "@%.*s", (int)s->name.len, s->name.ptr);
                } break;
                case 'S': {
                    Symbol *s = c->syms[in->imm];
                    fprintf(out, "@%.*s", (int)s->name.len, s->name.ptr);
                } break;
                case 'F': {
                    IrFunc *g = m->fns[in->imm];
                    fprintf(out, "@%.*s", (int)g->name.len, g->name.ptr);
                } break;
                case 'l': {
                    u32 n = ir_list_count(f, in->list);
                    fputc('(', out);
                    for (u32 k = 0; k < n; k++) {
                        IrValue o = ir_list_items(f, in->list)[k];
                        if (in->op == IR_PHI) fprintf(out, "%sb%u: %%%u", k ? ", " : "", b->preds[k], o);
                        else fprintf(out, "%s%%%u", k ? ", " : "", o);
                    }
                    fputc(')', out);
                } break;
                }
            }
            fputc('\n', out);
        }
    }
    fputs("}\n\n", out);
}
