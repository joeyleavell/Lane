// interp.c: runs IR directly.
//
// It runs `test` blocks today, and will run comptime code and project.lane.
// Values are kept in their memory layout (the same scalar block layout the
// CPU and GPU use), so loads and stores are plain copies and slices point
// into real host memory. A varying value is lane_count copies, one per lane.
// The lane count is chosen per run, so tests can show that code does not
// depend on it.

typedef struct FnLayout {
    u64 *offset;      // per instruction: byte offset of its value in the frame
    u32 *size;        // per instruction: bytes per lane
    u64  frame_size;
    bool ready;
} FnLayout;

typedef struct KernelCtx {
    u32  group_id[3], group_count[3], group_size[3];
    u32  subgroup;
    u32  gangs;
    u8  *shared;
} KernelCtx;

typedef struct Interp {
    Checker  *c;
    IrModule *m;
    Types    *t;
    u32       lanes;
    FnLayout *layouts;
    u8       *stack;
    u64       stack_size, stack_top;
    u32       layout_cap;
    u8      **global_mem;
    u8       *global_state;   // 0 = not initialized, 1 = initializing, 2 = ready
    u32       global_cap;
    KernelCtx *kernel;
    u32       depth;
    bool      comptime;       // running for the checker: lowers callees on demand, counts fuel
    u64       fuel;           // instructions left (comptime)
    bool      out_of_fuel;
    bool      used_spmd;      // the result may depend on lane_count
    bool      callee_errors;  // a function it called has errors (already reported)
    struct GpuRunner *gpu;    // lane test --gpu: dispatches also run on the GPU and must agree
    struct NativeRunner *native;   // lane test --native: dispatches also run as native code
    bool      barrier_unsupported;
    bool      failed;
    char      message[1024];
} Interp;

static bool ensure_lowered(Checker *c, IrModule *m, u32 fi);   // comptime.c
typedef struct Frame Frame;
static void gpu_dispatch(Interp *I, Frame *fr, IrInst *in);    // gpu_run.c
static void native_dispatch(Interp *I, Frame *fr, IrInst *in); // native_run.c
static void *gpu_heap_alloc(Interp *I, u64 size, u64 align);  // gpu_run.c

struct Frame {
    IrFunc   *f;
    FnLayout *lay;
    u8       *base;
};

// ---------------------------------------------------------------------------
// Threads under the interpreter (cpu.spawn, and C callbacks from other
// threads). One thread interprets at a time: a lock handed over around C
// calls, while joining, and every few thousand instructions, so a thread
// spinning on an atomic lets the others run. Each thread has its own stack
// and failure; the program, its memory and its module variables are shared.

typedef struct InterpThread {
    u8        *stack;
    u64        stack_size, stack_top;
    u32        depth;
    bool       failed;
    char       message[1024];
    KernelCtx *kernel;
    Interp    *I;              // a spawned thread: what it runs
    u32        fi;
    u64        block;
    HANDLE     handle;
} InterpThread;

static struct { CRITICAL_SECTION cs; bool on; u32 tick; volatile LONG waiting, handoffs; } g_gil;
static __declspec(thread) InterpThread *t_interp;

static void gil_save(Interp *I, InterpThread *ts) {
    ts->stack = I->stack; ts->stack_size = I->stack_size; ts->stack_top = I->stack_top; ts->depth = I->depth;
    ts->failed = I->failed; ts->kernel = I->kernel;
    memcpy(ts->message, I->message, sizeof ts->message);
}

static void gil_load(Interp *I, InterpThread *ts) {
    I->stack = ts->stack; I->stack_size = ts->stack_size; I->stack_top = ts->stack_top; I->depth = ts->depth;
    I->failed = ts->failed; I->kernel = ts->kernel;
    memcpy(I->message, ts->message, sizeof I->message);
}

// From the first spawn or callback on: the running thread holds the lock.
static void gil_enable(Interp *I) {
    if (g_gil.on) return;
    InitializeCriticalSection(&g_gil.cs);
    EnterCriticalSection(&g_gil.cs);
    t_interp = calloc(1, sizeof *t_interp);
    gil_save(I, t_interp);
    g_gil.on = true;
}

static void gil_release(Interp *I) {
    if (!g_gil.on) return;
    gil_save(I, t_interp);
    LeaveCriticalSection(&g_gil.cs);
}

static void gil_acquire(Interp *I) {
    if (!g_gil.on) return;
    InterlockedIncrement(&g_gil.waiting);
    EnterCriticalSection(&g_gil.cs);
    InterlockedDecrement(&g_gil.waiting);
    InterlockedIncrement(&g_gil.handoffs);
    gil_load(I, t_interp);
}

// Lets a waiting thread run: the lock is not fair, so this waits until
// another thread has taken it before asking for it again.
static void gil_yield(Interp *I) {
    g_gil.tick = 0;
    if (!g_gil.waiting) return;
    LONG h = g_gil.handoffs;
    gil_release(I);
    while (g_gil.handoffs == h && g_gil.waiting) SwitchToThread();
    gil_acquire(I);
}

static void interp_fail_at(Interp *I, IrFunc *f, u32 node, const char *fmt, ...) {
    if (I->failed) return;
    I->failed = true;
    char loc[512] = "";
    if (f && node && f->module < I->c->module_count) {
        Unit *u = &I->c->modules[f->module]->units[f->unit];
        u32 tok = u->ast.token[node];
        u32 line, col;
        offset_to_line_col(u->text, u->toks.offset[tok], &line, &col);
        snprintf(loc, sizeof loc, "%s:%u:%u: ", u->path, line, col);
    }
    char msg[768];
    va_list args;
    va_start(args, fmt);
    vsnprintf(msg, sizeof msg, fmt, args);
    va_end(args);
    snprintf(I->message, sizeof I->message, "%s%s", loc, msg);
}

// ---------------------------------------------------------------------------
// Scalars

enum { SC_INT, SC_FLOAT, SC_BOOL, SC_OTHER };

typedef struct Sc {
    u8  k;
    u8  sg;
    u8  bf16;
    u8  size;
    u16 bits;
} Sc;

static Sc scalar_of(Interp *I, TypeId id) {
    const Type *ty = type_get(I->t, id);
    switch ((TypeKind)ty->kind) {
    case TY_INT: {
        u32 b = ty->bits;
        return (Sc){ SC_INT, (ty->flags & TF_SIGNED) != 0, 0, (u8)(b <= 8 ? 1 : b <= 16 ? 2 : b <= 32 ? 4 : 8), (u16)b };
    }
    case TY_FLOAT: return (Sc){ SC_FLOAT, 1, (ty->flags & TF_BF16) != 0, (u8)(ty->bits / 8), ty->bits };
    case TY_BOOL:  return (Sc){ SC_BOOL, 0, 0, 1, 1 };
    case TY_ENUM: case TY_PACKED: return scalar_of(I, I->c->syms[ty->decl]->backing);
    case TY_PTR: case TY_FNPTR: return (Sc){ SC_INT, 0, 0, 8, 64 };
    default:       return (Sc){ SC_OTHER, 0, 0, 0, 0 };
    }
}

static TypeId elem_of(Interp *I, TypeId id) {
    TypeKind k = type_kind(I->t, id);
    return (k == TY_VECTOR || k == TY_MATRIX) ? type_get(I->t, id)->elem : id;
}

static u32 count_of(Interp *I, TypeId id) {
    const Type *ty = type_get(I->t, id);
    if (ty->kind == TY_VECTOR) return (u32)ty->count;
    if (ty->kind == TY_MATRIX) return (u32)ty->count * ty->bits;
    return 1;
}

static u64 tsize(Interp *I, TypeId id) {
    if (!id || id == I->t->t_void) return 0;
    return type_size(I->c, id);
}

static i64 norm_int(u64 v, u32 bits, bool sg) {
    if (bits >= 64) return (i64)v;
    u64 mask = (1ull << bits) - 1;
    v &= mask;
    if (sg && (v >> (bits - 1)) & 1) v |= ~mask;
    return (i64)v;
}

static i64 rd_int(const u8 *p, Sc s) {
    u64 v = 0;
    memcpy(&v, p, s.size);
    return norm_int(v, s.bits, s.sg);
}

static void wr_int(u8 *p, Sc s, i64 v) {
    u64 x = (u64)norm_int((u64)v, s.bits, s.sg);
    memcpy(p, &x, s.size);
}

static float ftz(float x) {
    u32 b;
    memcpy(&b, &x, 4);
    if ((b & 0x7f800000) == 0 && (b & 0x007fffff)) b &= 0x80000000;   // denormal -> signed zero
    memcpy(&x, &b, 4);
    return x;
}

static double rd_float(const u8 *p, Sc s) {
    if (s.bits == 64) { double d; memcpy(&d, p, 8); return d; }
    if (s.bits == 32) { float x; memcpy(&x, p, 4); return (double)ftz(x); }
    u16 h;
    memcpy(&h, p, 2);
    return (double)(s.bf16 ? bf16_to_f32(h) : f16_to_f32(h));
}

static void wr_float(u8 *p, Sc s, double d) {
    if (s.bits == 64) { memcpy(p, &d, 8); return; }
    float x = ftz((float)d);
    if (s.bits == 32) { memcpy(p, &x, 4); return; }
    u16 h = s.bf16 ? f32_to_bf16(x) : f32_to_f16(x);
    if (!s.bf16 && (h & 0x7c00) == 0) h &= 0x8000;   // f16 denormals flush too
    memcpy(p, &h, 2);
}

static i64 int_min(u32 bits, bool sg) { return sg ? (bits >= 64 ? INT64_MIN : -(i64)(1ull << (bits - 1))) : 0; }
static i64 int_max_s(u32 bits) { return bits >= 64 ? INT64_MAX : (i64)((1ull << (bits - 1)) - 1); }
static u64 int_max_u(u32 bits) { return bits >= 64 ? UINT64_MAX : (1ull << bits) - 1; }

// ---------------------------------------------------------------------------
// Frames

static FnLayout *layout_of(Interp *I, u32 fi) {
    if (fi >= I->layout_cap) {   // compile-time evaluation lowers functions as it goes
        u32 cap = I->m->fn_count + 16;
        FnLayout *n = arena_array(I->c->arena, FnLayout, cap);
        if (I->layout_cap) memcpy(n, I->layouts, sizeof(FnLayout) * I->layout_cap);
        I->layouts = n;
        I->layout_cap = cap;
    }
    FnLayout *L = &I->layouts[fi];
    if (L->ready) return L;
    IrFunc *f = I->m->fns[fi];
    L->offset = arena_array(I->c->arena, u64, f->inst_count + 1);
    L->size = arena_array(I->c->arena, u32, f->inst_count + 1);
    u64 off = 0;
    for (IrValue v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        u64 s = tsize(I, in->type);
        L->size[v] = (u32)s;
        u64 total = s * (in->varying ? I->lanes : 1);
        if (in->op == IR_ALLOCA && !in->flags) {
            // The value is the address; the memory follows it.
            total += tsize(I, type_get(I->t, in->type)->elem) * (in->varying ? I->lanes : 1) + 16;
        }
        off = (off + 15) & ~15ull;
        L->offset[v] = off;
        off += total;
    }
    L->frame_size = (off + 15) & ~15ull;
    L->ready = true;
    return L;
}

typedef struct VRef {
    u8  *p;
    u64  stride;   // 0 for uniform values: every lane reads the same bytes
} VRef;

static VRef vref(Frame *fr, IrValue v) {
    IrInst *in = &fr->f->insts[v];
    return (VRef){ fr->base + fr->lay->offset[v], in->varying ? fr->lay->size[v] : 0 };
}

static u8 *lane_ptr(VRef r, u32 lane) { return r.p + r.stride * lane; }

static bool lane_on(Frame *fr, IrValue mask, u32 lane) {
    if (!mask) return true;
    return *lane_ptr(vref(fr, mask), lane) != 0;
}

static u32 lanes_of(Interp *I, IrInst *in) { return in->varying ? I->lanes : 1; }

static bool any_on(Interp *I, Frame *fr, IrValue mask) {
    for (u32 k = 0; k < I->lanes; k++) if (lane_on(fr, mask, k)) return true;
    return false;
}

// Copies a value, broadcasting a uniform source into a varying destination.
static void copy_value(Interp *I, u8 *dst, bool dst_varying, VRef src, u64 size) {
    u32 n = dst_varying ? I->lanes : 1;
    for (u32 k = 0; k < n; k++) memcpy(dst + size * k, lane_ptr(src, k), size);
}

// ---------------------------------------------------------------------------
// Element-wise operations

static void exec_binary(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    IrFunc *f = fr->f;
    TypeId at = f->insts[in->a].type, bt = f->insts[in->b].type;
    Sc sa = scalar_of(I, elem_of(I, at)), sb = scalar_of(I, elem_of(I, bt)), sr = scalar_of(I, elem_of(I, in->type));
    u32 E = count_of(I, at);
    u32 bstride = count_of(I, bt) > 1 ? sb.size : 0;
    VRef A = vref(fr, in->a), B = vref(fr, in->b);
    u32 rsize = (u32)tsize(I, in->type);
    for (u32 k = 0; k < lanes_of(I, in); k++) {
        for (u32 e = 0; e < E; e++) {
            const u8 *pa = lane_ptr(A, k) + e * sa.size, *pb = lane_ptr(B, k) + e * bstride;
            u8 *pr = out + (u64)rsize * k + e * sr.size;
            u8 op = in->op;
            if (sa.k == SC_FLOAT) {
                double x = rd_float(pa, sa), y = rd_float(pb, sb), r = 0;
                switch (op) {
                case IR_ADD: r = x + y; break;
                case IR_SUB: r = x - y; break;
                case IR_MUL: r = x * y; break;
                case IR_DIV: r = x / y; break;
                case IR_REM: r = fmod(x, y); break;
                case IR_EQ: *pr = x == y; continue;
                case IR_NE: *pr = x != y; continue;
                case IR_LT: *pr = x < y; continue;
                case IR_LE: *pr = x <= y; continue;
                case IR_GT: *pr = x > y; continue;
                case IR_GE: *pr = x >= y; continue;
                }
                if (sa.bits == 32) r = (double)(float)r;
                wr_float(pr, sr, r);
                continue;
            }
            if (sa.k == SC_BOOL) {
                bool x = *pa != 0, y = *pb != 0;
                switch (op) {
                case IR_AND: *pr = x && y; break;
                case IR_OR:  *pr = x || y; break;
                case IR_XOR: case IR_NE: *pr = x != y; break;
                case IR_EQ:  *pr = x == y; break;
                default:     *pr = 0; break;
                }
                continue;
            }
            i64 x = rd_int(pa, sa), y = rd_int(pb, sb);
            u64 ux = (u64)x, uy = (u64)y;
            bool sg = sa.sg;
            u32 bits = sa.bits;
            i64 r = 0;
            switch (op) {
            case IR_ADD: r = (i64)(ux + uy); break;
            case IR_SUB: r = (i64)(ux - uy); break;
            case IR_MUL: r = (i64)(ux * uy); break;
            case IR_DIV:
                if (y == 0) r = 0;
                else if (sg) r = (x == INT64_MIN && y == -1) ? x : x / y;
                else r = (i64)(ux / uy);
                break;
            case IR_REM:
                if (y == 0) r = x;
                else if (sg) r = y == -1 ? 0 : x % y;
                else r = (i64)((u64)x % (u64)y);
                break;
            case IR_SAT_ADD: case IR_SAT_SUB: case IR_SAT_MUL: {
                if (sg) {
                    i64 res;
                    bool ovf = op == IR_SAT_ADD ? __builtin_add_overflow(x, y, &res)
                             : op == IR_SAT_SUB ? __builtin_sub_overflow(x, y, &res) : __builtin_mul_overflow(x, y, &res);
                    i64 lo = int_min(bits, true), hi = int_max_s(bits);
                    if (ovf) res = ((op == IR_SAT_MUL) ? ((x < 0) != (y < 0)) : (op == IR_SAT_ADD ? x < 0 : x < y)) ? lo : hi;
                    r = res < lo ? lo : res > hi ? hi : res;
                } else {
                    u64 res;
                    bool ovf = op == IR_SAT_ADD ? __builtin_add_overflow(ux, uy, &res)
                             : op == IR_SAT_SUB ? __builtin_sub_overflow(ux, uy, &res) : __builtin_mul_overflow(ux, uy, &res);
                    u64 hi = int_max_u(bits);
                    if (op == IR_SAT_SUB && ux < uy) res = 0;
                    else if (ovf || res > hi) res = hi;
                    r = (i64)res;
                }
            } break;
            case IR_AND: r = x & y; break;
            case IR_OR:  r = x | y; break;
            case IR_XOR: r = x ^ y; break;
            case IR_SHL: r = (uy >= bits) ? 0 : (i64)(ux << uy); break;
            case IR_SHR:
                if (sg) r = (uy >= bits) ? (x < 0 ? -1 : 0) : x >> uy;
                else r = (uy >= bits) ? 0 : (i64)((u64)x >> uy);
                break;
            case IR_EQ: *pr = x == y; continue;
            case IR_NE: *pr = x != y; continue;
            case IR_LT: *pr = sg ? x < y : ux < uy; continue;
            case IR_LE: *pr = sg ? x <= y : ux <= uy; continue;
            case IR_GT: *pr = sg ? x > y : ux > uy; continue;
            case IR_GE: *pr = sg ? x >= y : ux >= uy; continue;
            }
            wr_int(pr, sr, r);
        }
    }
}

static void exec_unary(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    TypeId at = fr->f->insts[in->a].type;
    Sc s = scalar_of(I, elem_of(I, at));
    u32 E = count_of(I, at);
    VRef A = vref(fr, in->a);
    u32 rsize = (u32)tsize(I, in->type);
    for (u32 k = 0; k < lanes_of(I, in); k++) {
        for (u32 e = 0; e < E; e++) {
            const u8 *pa = lane_ptr(A, k) + e * s.size;
            u8 *pr = out + (u64)rsize * k + e * s.size;
            if (s.k == SC_FLOAT) wr_float(pr, s, -rd_float(pa, s));
            else if (s.k == SC_BOOL) *pr = !*pa;
            else wr_int(pr, s, in->op == IR_NEG ? (i64)(0 - (u64)rd_int(pa, s)) : ~rd_int(pa, s));
        }
    }
}

static void convert_scalar_value(const u8 *src, Sc fs, u8 *dst, Sc ts, u32 mode) {
    if (ts.k == SC_FLOAT) {
        double d = fs.k == SC_FLOAT ? rd_float(src, fs)
                 : fs.k == SC_BOOL ? (double)(*src != 0)
                 : fs.sg ? (double)rd_int(src, fs) : (double)(u64)rd_int(src, fs);
        wr_float(dst, ts, d);
        return;
    }
    if (ts.k == SC_BOOL) { *dst = fs.k == SC_FLOAT ? rd_float(src, fs) != 0 : rd_int(src, fs) != 0; return; }
    i64 v;
    if (fs.k == SC_FLOAT) {
        double d = rd_float(src, fs);
        double lo = ts.sg ? (double)int_min(ts.bits, true) : 0.0;
        double hi = ts.sg ? (double)int_max_s(ts.bits) : (double)int_max_u(ts.bits);
        if (d != d) v = 0;
        else if (d <= lo) v = ts.sg ? int_min(ts.bits, true) : 0;
        else if (d >= hi) v = ts.sg ? int_max_s(ts.bits) : (i64)int_max_u(ts.bits);
        else v = ts.sg ? (i64)d : (i64)(u64)d;
        wr_int(dst, ts, v);
        return;
    }
    v = fs.k == SC_BOOL ? (*src != 0) : rd_int(src, fs);
    if (mode == CONV_SAT) {
        bool neg = fs.sg && v < 0;
        if (ts.sg) {
            i64 lo = int_min(ts.bits, true), hi = int_max_s(ts.bits);
            if (!fs.sg && (u64)v > (u64)hi) v = hi;
            else if (v < lo) v = lo;
            else if (v > hi) v = hi;
        } else {
            u64 hi = int_max_u(ts.bits);
            if (neg) v = 0;
            else if ((u64)v > hi) v = (i64)hi;
        }
    }
    wr_int(dst, ts, v);
}

static void exec_convert(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    TypeId at = fr->f->insts[in->a].type;
    Sc fs = scalar_of(I, elem_of(I, at)), ts = scalar_of(I, elem_of(I, in->type));
    u32 E = count_of(I, in->type);
    VRef A = vref(fr, in->a);
    u32 rsize = (u32)tsize(I, in->type);
    for (u32 k = 0; k < lanes_of(I, in); k++) {
        for (u32 e = 0; e < E; e++) {
            convert_scalar_value(lane_ptr(A, k) + e * fs.size, fs, out + (u64)rsize * k + e * ts.size, ts, in->imm);
        }
    }
}

// ---------------------------------------------------------------------------
// Aggregates

static void member_of(Interp *I, TypeId agg, u32 index, u64 *off, TypeId *mt) {
    const Type ty = *type_get(I->t, agg);
    if (ty.kind == TY_STRUCT || ty.kind == TY_RESOURCES) type_size(I->c, agg);   // computes field offsets
    switch ((TypeKind)ty.kind) {
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = I->c->syms[ty.decl];
        *off = s->fields[index].offset;
        *mt = s->fields[index].type;
        return;
    }
    case TY_TUPLE:
        *off = tuple_offset(I->c, agg, index);
        *mt = type_tuple_elem(I->t, agg, index);
        return;
    case TY_ARRAY: case TY_VECTOR:
        *mt = ty.elem;
        *off = tsize(I, ty.elem) * index;
        return;
    case TY_MATRIX:
        *mt = type_vector(I->t, ty.elem, ty.bits);
        *off = tsize(I, *mt) * index;
        return;
    default:
        *off = 0;
        *mt = agg;
        return;
    }
}

static u32 member_count(Interp *I, TypeId agg) {
    const Type *ty = type_get(I->t, agg);
    switch ((TypeKind)ty->kind) {
    case TY_STRUCT: case TY_RESOURCES: return I->c->syms[ty->decl]->field_count;
    case TY_TUPLE: return type_tuple_count(I->t, agg);
    case TY_ARRAY: case TY_VECTOR: case TY_MATRIX: return (u32)ty->count;
    default: return 0;
    }
}

static u64 rd_index(Interp *I, Frame *fr, IrValue v, u32 lane, bool *negative) {
    Sc s = scalar_of(I, fr->f->insts[v].type);
    i64 x = rd_int(lane_ptr(vref(fr, v), lane), s);
    *negative = s.sg && x < 0;
    return (u64)x;
}

// ---------------------------------------------------------------------------
// Math

static double math1(u32 kind, double x, bool is_f32) {
    switch (kind) {
    case MATH_SQRT:  return sqrt(x);
    case MATH_FLOOR: return floor(x);
    case MATH_CEIL:  return ceil(x);
    case MATH_ROUND: return nearbyint(x);   // ties to even
    case MATH_SIN:   return is_f32 ? (double)sinf((float)x) : sin(x);
    case MATH_TAN:   return is_f32 ? (double)tanf((float)x) : tan(x);
    case MATH_COS:   return is_f32 ? (double)cosf((float)x) : cos(x);
    case MATH_EXP:   return is_f32 ? (double)expf((float)x) : exp(x);
    case MATH_LOG:   return is_f32 ? (double)logf((float)x) : log(x);
    case MATH_ABS:   return fabs(x);
    default:         return x;
    }
}

static i64 bitop(u32 kind, i64 v, Sc s, u32 amount) {
    u32 bits = s.bits;
    u64 x = (u64)v & int_max_u(bits);
    switch (kind) {
    case MATH_POPCOUNT: return __builtin_popcountll(x);
    case MATH_CLZ:      return x ? __builtin_clzll(x) - (64 - (i64)bits) : bits;
    case MATH_CTZ:      return x ? __builtin_ctzll(x) : bits;
    case MATH_BIT_REVERSE: {
        u64 r = 0;
        for (u32 i = 0; i < bits; i++) if (x >> i & 1) r |= 1ull << (bits - 1 - i);
        return (i64)r;
    }
    case MATH_BYTE_SWAP: {
        u64 r = 0;
        u32 bytes = (bits + 7) / 8;
        for (u32 i = 0; i < bytes; i++) r |= ((x >> (8 * i)) & 0xff) << (8 * (bytes - 1 - i));
        return (i64)r;
    }
    case MATH_ROTL: case MATH_ROTR: {
        amount %= bits;
        if (!amount) return (i64)x;
        u64 l = kind == MATH_ROTL ? (x << amount) | (x >> (bits - amount)) : (x >> amount) | (x << (bits - amount));
        return (i64)(l & int_max_u(bits));
    }
    }
    return v;
}

static void exec_math(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    IrFunc *f = fr->f;
    TypeId at = f->insts[in->a].type;
    Sc s = scalar_of(I, elem_of(I, at)), sr = scalar_of(I, elem_of(I, in->type));
    u32 E = count_of(I, at);
    VRef A = vref(fr, in->a);
    VRef B = in->b ? vref(fr, in->b) : A, C = in->c ? vref(fr, in->c) : A;
    Sc sb = in->b ? scalar_of(I, elem_of(I, f->insts[in->b].type)) : s;
    u32 rsize = (u32)tsize(I, in->type);
    bool f32 = s.k == SC_FLOAT && s.bits == 32;
    for (u32 k = 0; k < lanes_of(I, in); k++) {
        const u8 *pa = lane_ptr(A, k), *pb = lane_ptr(B, k), *pc = lane_ptr(C, k);
        u8 *pr = out + (u64)rsize * k;
        switch (in->imm) {
        // dot: the first product, then a fused multiply-add per element (each rounded once;
        // f32: and flushed), in a fixed order: what every backend emits, so they agree exactly.
        #define ROUND_F(v) (f32 ? (double)ftz((float)(v)) : (v))
        case MATH_DOT: case MATH_LENGTH: case MATH_NORMALIZE: {
            double acc = 0;
            for (u32 e = 0; e < E; e++) {
                double x = rd_float(pa + e * s.size, s), y = in->imm == MATH_DOT ? rd_float(pb + e * s.size, s) : x;
                acc = !e ? ROUND_F(x * y) : f32 ? (double)ftz(fmaf((float)x, (float)y, (float)acc)) : fma(x, y, acc);
            }
            if (in->imm == MATH_DOT) { wr_float(pr, sr, acc); continue; }
            double len = ROUND_F(sqrt(acc));
            if (in->imm == MATH_LENGTH) { wr_float(pr, sr, len); continue; }
            for (u32 e = 0; e < E; e++) wr_float(pr + e * s.size, s, rd_float(pa + e * s.size, s) / len);
            continue;
        }
        case MATH_CROSS: {
            double a[3], b[3];
            for (u32 e = 0; e < 3; e++) { a[e] = rd_float(pa + e * s.size, s); b[e] = rd_float(pb + e * s.size, s); }
            for (u32 e = 0; e < 3; e++) {
                u32 j = (e + 1) % 3, k = (e + 2) % 3;
                wr_float(pr + e * s.size, s, ROUND_F(ROUND_F(a[j] * b[k]) - ROUND_F(a[k] * b[j])));
            }
            continue;
        }
        #undef ROUND_F
        }
        for (u32 e = 0; e < E; e++) {
            const u8 *xa = pa + e * s.size, *xb = pb + e * s.size, *xc = pc + e * s.size;
            u8 *xr = pr + e * sr.size;
            u32 kind = in->imm;
            if (kind >= MATH_POPCOUNT) {
                u32 amount = (kind == MATH_ROTL || kind == MATH_ROTR) ? (u32)rd_int(pb, sb) : 0;
                wr_int(xr, sr, bitop(kind, rd_int(xa, s), s, amount));
                continue;
            }
            if (s.k == SC_FLOAT) {
                double x = rd_float(xa, s), r;
                if (kind == MATH_FMA) r = f32 ? (double)fmaf((float)x, (float)rd_float(xb, s), (float)rd_float(xc, s))
                                              : fma(x, rd_float(xb, s), rd_float(xc, s));
                // min/max: a NaN operand gives the other one; clamp is min(max(x, lo), hi).
                else if (kind == MATH_MIN) { double y = rd_float(xb, s); r = x != x ? y : y < x ? y : x; }
                else if (kind == MATH_MAX) { double y = rd_float(xb, s); r = x != x ? y : y > x ? y : x; }
                else if (kind == MATH_CLAMP) {
                    double lo = rd_float(xb, s), hi = rd_float(xc, s);
                    double m = x != x ? lo : lo > x ? lo : x;
                    r = m != m ? hi : hi < m ? hi : m;
                }
                else if (kind == MATH_POW) r = f32 ? (double)powf((float)x, (float)rd_float(xb, s)) : pow(x, rd_float(xb, s));
                else if (kind == MATH_ATAN2) r = f32 ? (double)atan2f((float)x, (float)rd_float(xb, s)) : atan2(x, rd_float(xb, s));
                else r = math1(kind, x, f32);
                wr_float(xr, sr, r);
                continue;
            }
            i64 x = rd_int(xa, s), r = x;
            bool lt;
            switch (kind) {
            case MATH_ABS: r = (s.sg && x < 0) ? (i64)(0 - (u64)x) : x; break;
            case MATH_MIN: { i64 y = rd_int(xb, s); lt = s.sg ? y < x : (u64)y < (u64)x; r = lt ? y : x; } break;
            case MATH_MAX: { i64 y = rd_int(xb, s); lt = s.sg ? y > x : (u64)y > (u64)x; r = lt ? y : x; } break;
            case MATH_CLAMP: {
                i64 lo = rd_int(xb, s), hi = rd_int(xc, s);
                if (s.sg) r = x < lo ? lo : x > hi ? hi : x;
                else r = (u64)x < (u64)lo ? lo : (u64)x > (u64)hi ? hi : x;
            } break;
            }
            wr_int(xr, sr, r);
        }
    }
}

// ---------------------------------------------------------------------------
// Cross-lane operations

static void reduce_combine(u32 kind, Sc s, u8 *acc, const u8 *x) {
    if (s.k == SC_FLOAT) {
        double a = rd_float(acc, s), b = rd_float(x, s), r;
        r = kind == RED_ADD ? a + b : a != a ? b : kind == RED_MIN ? (b < a ? b : a) : (b > a ? b : a);
        if (s.bits == 32) r = (double)(float)r;
        wr_float(acc, s, r);
        return;
    }
    if (s.k == SC_BOOL) { *acc = kind == RED_AND ? (*acc && *x) : (*acc || *x); return; }
    i64 a = rd_int(acc, s), b = rd_int(x, s), r;
    switch (kind) {
    case RED_ADD: r = (i64)((u64)a + (u64)b); break;
    case RED_MIN: r = (s.sg ? b < a : (u64)b < (u64)a) ? b : a; break;
    case RED_MAX: r = (s.sg ? b > a : (u64)b > (u64)a) ? b : a; break;
    case RED_AND: r = a & b; break;
    default:      r = a | b; break;
    }
    wr_int(acc, s, r);
}

static void reduce_identity(u32 kind, Sc s, u8 *p) {
    if (s.k == SC_FLOAT) {
        wr_float(p, s, kind == RED_ADD ? 0.0 : kind == RED_MIN ? INFINITY : -INFINITY);
    } else if (s.k == SC_BOOL) {
        *p = kind == RED_AND;
    } else {
        i64 v = kind == RED_ADD || kind == RED_OR ? 0 : kind == RED_AND ? -1
              : kind == RED_MIN ? (s.sg ? int_max_s(s.bits) : (i64)int_max_u(s.bits)) : int_min(s.bits, s.sg);
        wr_int(p, s, v);
    }
}

// Reduces across lanes in a fixed tree order (pairs, then pairs of pairs),
// so the result does not depend on which target runs it, only on lane_count.
static void exec_reduce(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    TypeId t = in->type;
    Sc s = scalar_of(I, elem_of(I, t));
    u32 E = count_of(I, t);
    VRef A = vref(fr, in->a);
    u8 tmp[64][8];
    for (u32 e = 0; e < E; e++) {
        for (u32 k = 0; k < I->lanes; k++) {
            if (lane_on(fr, in->c, k)) memcpy(tmp[k], lane_ptr(A, k) + e * s.size, s.size);
            else reduce_identity(in->imm, s, tmp[k]);
        }
        for (u32 stride = 1; stride < I->lanes; stride *= 2) {
            for (u32 k = 0; k + stride < I->lanes; k += 2 * stride) reduce_combine(in->imm, s, tmp[k], tmp[k + stride]);
        }
        memcpy(out + e * s.size, tmp[0], s.size);
    }
}

// ---------------------------------------------------------------------------
// Externs the interpreter provides (std.mem, std.cpu)

static void *arena_param_ptr(Interp *I, Frame *fr, IrValue v) {
    u64 p;
    memcpy(&p, lane_ptr(vref(fr, v), 0), 8);
    (void)I;
    return (void *)(uintptr_t)p;
}

typedef struct HostArena { u64 base, reserved, committed, used; } HostArena;

// Allocates from an arena (the GPU heap for --gpu arenas); NULL when full.
static u8 *host_arena_push(Interp *I, HostArena *a, u64 size, u64 align) {
    if (!align) align = 1;
    if (!a->base) return gpu_heap_alloc(I, size, align);
    u64 start = (a->used + align - 1) & ~(align - 1);
    if (start + size > a->reserved || start + size < start) return NULL;
    if (start + size > a->committed) {
        u64 commit = ((start + size + 0xffff) & ~0xffffull) - a->committed;
        if (a->committed + commit > a->reserved) commit = a->reserved - a->committed;
        VirtualAlloc((void *)(uintptr_t)(a->base + a->committed), commit, MEM_COMMIT, PAGE_READWRITE);
        a->committed += commit;
    }
    a->used = start + size;
    return (u8 *)(uintptr_t)(a->base + start);
}

typedef struct HostAlloc {
    Interp    *I;
    HostArena *a;
} HostAlloc;

static void *host_alloc(void *ctx, u64 size) {
    HostAlloc *h = ctx;
    return host_arena_push(h->I, h->a, size, 16);
}

// lane run's program arguments (after --), as UTF-16; std.os.args skips the first.
static wchar_t **g_run_argv;
static int g_run_argc;

// Calling C: an extern "C" fn with @link("lib") is loaded from lib.dll and
// called with the Windows x64 convention. Each argument is one 8-byte slot (a
// value of 1, 2, 4 or 8 bytes, else a pointer to a copy) and goes to C as a
// variadic double: for variadic arguments the caller puts a double in both
// the integer and the float register (and in its stack slot), so whichever
// the callee reads holds the bits. A float result comes back in xmm0.
enum { FFI_MAX = 20 };
typedef u64 (*FfiInt)(u64, ...);
typedef u64 (*FfiIntF)(double, ...);
typedef double (*FfiFlt)(u64, ...);
typedef double (*FfiFltF)(double, ...);

static double ffi_d(u64 bits) { double d; memcpy(&d, &bits, 8); return d; }

#define FFI_REST(a) ffi_d(a[1]), ffi_d(a[2]), ffi_d(a[3]), ffi_d(a[4]), ffi_d(a[5]), ffi_d(a[6]), ffi_d(a[7]), \
    ffi_d(a[8]), ffi_d(a[9]), ffi_d(a[10]), ffi_d(a[11]), ffi_d(a[12]), ffi_d(a[13]), ffi_d(a[14]), ffi_d(a[15]), \
    ffi_d(a[16]), ffi_d(a[17]), ffi_d(a[18]), ffi_d(a[19])

// An extern "C" function's address, loaded from its DLL the first time.
static void *ffi_load(Interp *I, Frame *fr, IrInst *in, Symbol *s) {
    if (I->comptime) {
        interp_fail_at(I, fr->f, in->node, "C functions (@link) are not called at compile time");
        return NULL;
    }
    if (!s->ffi) {
        char lib[80], name[256];
        snprintf(lib, sizeof lib, "%.*s.dll", (int)s->link.len, s->link.ptr);
        snprintf(name, sizeof name, "%.*s", (int)s->name.len, s->name.ptr);
        HMODULE h = LoadLibraryA(lib);
        if (!h) { interp_fail_at(I, fr->f, in->node, "cannot load %s (for '%s')", lib, name); return NULL; }
        s->ffi = (void *)GetProcAddress(h, name);
        if (!s->ffi) { interp_fail_at(I, fr->f, in->node, "%s has no function '%s'", lib, name); return NULL; }
    }
    return s->ffi;
}

static void exec_ffi_call(Interp *I, Frame *fr, IrInst *in, void *fp, u8 *out);

static void exec_ffi(Interp *I, Frame *fr, IrInst *in, Symbol *s, u8 *out) {
    void *fp = ffi_load(I, fr, in, s);
    if (fp) exec_ffi_call(I, fr, in, fp, out);
}

static void exec_ffi_call(Interp *I, Frame *fr, IrInst *in, void *fp, u8 *out) {
    if (I->comptime) {
        interp_fail_at(I, fr->f, in->node, "C functions are not called at compile time");
        return;
    }
    u32 *args = ir_list_items(fr->f, in->list);
    u32 n = ir_list_count(fr->f, in->list);
    TypeId rt = in->type;
    bool has_ret = rt && rt != I->c->types.t_void;
    u64 rsize = has_ret ? tsize(I, rt) : 0;
    bool float_ret = has_ret && type_kind(&I->c->types, rt) == TY_FLOAT;
    bool big_ret = has_ret && !float_ret && rsize != 1 && rsize != 2 && rsize != 4 && rsize != 8;
    if (n + big_ret > FFI_MAX) { interp_fail_at(I, fr->f, in->node, "C calls with more than %d arguments", FFI_MAX); return; }
    u64 a[FFI_MAX] = { 0 };
    u8 copies[FFI_MAX][256];
    u8 big[512];
    u32 at = 0;
    if (big_ret) {
        if (rsize > sizeof big) { interp_fail_at(I, fr->f, in->node, "a C result this large"); return; }
        a[at++] = (u64)(uintptr_t)big;
    }
    bool first_float = false;
    for (u32 i = 0; i < n; i++) {
        if (vref(fr, args[i]).stride) { interp_fail_at(I, fr->f, in->node, "C calls with varying values"); return; }
        TypeId t = fr->f->insts[args[i]].type;
        u64 size = tsize(I, t);
        const u8 *p = lane_ptr(vref(fr, args[i]), 0);
        if (at == 0) first_float = type_kind(&I->c->types, t) == TY_FLOAT;
        if (size == 1 || size == 2 || size == 4 || size == 8) {
            memcpy(&a[at], p, (size_t)size);
        } else {
            if (size > sizeof copies[0]) { interp_fail_at(I, fr->f, in->node, "a C argument this large"); return; }
            memcpy(copies[i], p, (size_t)size);
            a[at] = (u64)(uintptr_t)copies[i];
        }
        at++;
    }
    u64 r = 0;
    gil_release(I);   // a C call may block, or call back into Lane from another thread
    if (float_ret) {
        double d = first_float ? ((FfiFltF)fp)(ffi_d(a[0]), FFI_REST(a)) : ((FfiFlt)fp)(a[0], FFI_REST(a));
        memcpy(&r, &d, 8);
    } else {
        r = first_float ? ((FfiIntF)fp)(ffi_d(a[0]), FFI_REST(a)) : ((FfiInt)fp)(a[0], FFI_REST(a));
    }
    gil_acquire(I);
    if (!has_ret) return;
    if (big_ret) memcpy(out, big, (size_t)rsize);
    else memcpy(out, &r, (size_t)rsize);
}

static bool kernel_spirv(Checker *c, IrModule *m, u32 kernel_fi, u32 lanes);   // spirv_gen.c

// gpu.spirv(kernel): the words, made at the program's GPU lane count.
static void exec_gpu_spirv(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    if (I->comptime) { interp_fail_at(I, fr->f, in->node, "gpu.spirv is not available at compile time"); return; }
    IrFunc *k = I->m->fns[in->imm];
    u32 errors = I->c->diags->error_count;
    if (!kernel_spirv(I->c, I->m, in->imm, module_gpu_lanes(I->c, fr->f->module))) {
        if (I->c->diags->error_count > errors) diags_print(I->c->diags, false);
        interp_fail_at(I, fr->f, in->node, "kernel '%.*s' does not compile to SPIR-V", (int)k->name.len, k->name.ptr);
        return;
    }
    u64 s[2] = { (u64)(uintptr_t)k->spv_words, k->spv_count };
    memcpy(out, s, 16);
}

static void interp_call(Interp *I, u32 fi, const VRef *args, VRef mask, u8 *ret_out);

static DWORD WINAPI interp_thread_main(void *p) {
    InterpThread *ts = p;
    t_interp = ts;
    Interp *I = ts->I;
    gil_acquire(I);
    VRef arg = { (u8 *)&ts->block, 0 }, none = { 0 };
    __try {
        interp_call(I, ts->fi, &arg, none, NULL);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        interp_fail_at(I, I->m->fns[ts->fi], 0, "invalid memory access");
    }
    gil_release(I);
    return 0;
}

static InterpThread *interp_thread_new(Interp *I) {
    InterpThread *ts = calloc(1, sizeof *ts);
    ts->I = I;
    ts->stack_size = 16ull << 20;
    ts->stack = VirtualAlloc(NULL, ts->stack_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return ts;
}

// C callbacks (an extern "C" fn with a body, used as a C function pointer):
// a fixed set of C functions, each standing for one Lane function. A call
// runs it in the interpreter, on whatever thread C calls it from. Integer and
// pointer arguments only; desc: [count, result, each argument] (bits, | 0x80 signed).
typedef struct InterpCb { Interp *I; u32 fi; u8 desc[24]; } InterpCb;
enum { INTERP_CB_MAX = 64 };
static InterpCb g_interp_cbs[INTERP_CB_MAX];
static volatile LONG g_interp_cb_count;

static u64 interp_cb_run(u32 k, const u64 *a) {
    InterpCb *cb = &g_interp_cbs[k];
    Interp *I = cb->I;
    if (!t_interp) t_interp = interp_thread_new(I);   // a thread the interpreter has not seen
    gil_acquire(I);
    u8 vals[16][8];
    VRef refs[16];
    for (u32 i = 0; i < cb->desc[0] && i < 16; i++) {
        memcpy(vals[i], &a[i], 8);
        refs[i] = (VRef){ vals[i], 0 };
    }
    u64 r = 0;
    VRef none = { 0 };
    if (!I->failed) interp_call(I, cb->fi, refs, none, (u8 *)&r);
    gil_release(I);
    u32 bits = cb->desc[1] & 0x7F;
    if (bits && bits < 64) {
        u64 m = (1ull << bits) - 1;
        r &= m;
        if ((cb->desc[1] & 0x80) && (r >> (bits - 1)) & 1) r |= ~m;
    }
    return r;
}

#define INTERP_CB(k) static u64 interp_cb_##k(u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7, \
    u64 a8, u64 a9) { u64 a[10] = { a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 }; return interp_cb_run(k, a); }
#define INTERP_CB8(k) INTERP_CB(k##0) INTERP_CB(k##1) INTERP_CB(k##2) INTERP_CB(k##3) INTERP_CB(k##4) \
    INTERP_CB(k##5) INTERP_CB(k##6) INTERP_CB(k##7)
INTERP_CB8(0) INTERP_CB8(1) INTERP_CB8(2) INTERP_CB8(3) INTERP_CB8(4) INTERP_CB8(5) INTERP_CB8(6) INTERP_CB8(7)
#define INTERP_CBP8(k) interp_cb_##k##0, interp_cb_##k##1, interp_cb_##k##2, interp_cb_##k##3, interp_cb_##k##4, \
    interp_cb_##k##5, interp_cb_##k##6, interp_cb_##k##7
static void *const g_interp_cb_fns[INTERP_CB_MAX] = {
    INTERP_CBP8(0), INTERP_CBP8(1), INTERP_CBP8(2), INTERP_CBP8(3), INTERP_CBP8(4), INTERP_CBP8(5), INTERP_CBP8(6),
    INTERP_CBP8(7),
};

// IR_EXTERN_ADDR, IR_CALL_PTR, IR_CALL_C: functions as values.
static void exec_fn_value(Interp *I, Frame *fr, IrInst *in, u8 *out, u32 size) {
    if (in->op == IR_EXTERN_ADDR) {
        void *fp = ffi_load(I, fr, in, I->c->syms[in->imm]);
        u64 v = (u64)(uintptr_t)fp;
        memcpy(out, &v, 8);
        return;
    }
    u64 target = 0;
    memcpy(&target, lane_ptr(vref(fr, in->a), 0), 8);
    if (!target) { interp_fail_at(I, fr->f, in->node, "a call through a null function value"); return; }
    if (in->op == IR_CALL_C) { exec_ffi_call(I, fr, in, (void *)(uintptr_t)target, out); return; }
    if (target > I->m->fn_count) {   // an address, not a function of this program (a library's, from std.lib)
        interp_fail_at(I, fr->f, in->node, "a call through a function value that is not this program's: "
                                           "a library's export (std.lib) runs only in a native build (lane build)");
        return;
    }
    u32 *items = ir_list_items(fr->f, in->list);
    u32 n = ir_list_count(fr->f, in->list);
    VRef vals[64];
    for (u32 j = 0; j < n && j < 64; j++) vals[j] = vref(fr, items[j]);
    VRef none = { 0 };
    interp_call(I, (u32)target - 1, vals, none, size ? out : NULL);
}

static void exec_extern(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    Symbol *s = I->c->syms[in->imm];
    u32 *args = ir_list_items(fr->f, in->list);
    u32 n = ir_list_count(fr->f, in->list);
    if (str_eq(s->name, STR("lane_arena_reserve")) && n == 1) {
        u64 size;
        memcpy(&size, lane_ptr(vref(fr, args[0]), 0), 8);
        // Under --gpu, arenas allocate from the GPU heap (base 0 marks them).
        HostArena a = { I->gpu ? 0 : (u64)(uintptr_t)VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_READWRITE), size, 0, 0 };
        if (I->gpu) { memcpy(out, &a, sizeof a); return; }
        if (!a.base) { interp_fail_at(I, fr->f, in->node, "cannot reserve %llu bytes", (unsigned long long)size); return; }
        memcpy(out, &a, sizeof a);
        return;
    }
    if (str_eq(s->name, STR("lane_arena_push")) && n == 3) {
        HostArena *a = arena_param_ptr(I, fr, args[0]);
        u64 size, align;
        memcpy(&size, lane_ptr(vref(fr, args[1]), 0), 8);
        memcpy(&align, lane_ptr(vref(fr, args[2]), 0), 8);
        u8 *p = host_arena_push(I, a, size, align);
        if (!p) { interp_fail_at(I, fr->f, in->node, a->base ? "arena is out of reserved space" : "the GPU heap is full"); return; }
        u64 addr = (u64)(uintptr_t)p;
        memcpy(out, &addr, 8);
        return;
    }
    // std.cpu's threads, and C callbacks.
    if (str_eq(s->name, STR("lane_thread_spawn")) || str_eq(s->name, STR("lane_thread_join")) ||
        str_eq(s->name, STR("lane_c_callback"))) {
        if (I->comptime) { interp_fail_at(I, fr->f, in->node, "threads and C callbacks are not available at compile time"); return; }
        u64 x = 0, y = 0;
        memcpy(&x, lane_ptr(vref(fr, args[0]), 0), 8);
        if (n > 1) memcpy(&y, lane_ptr(vref(fr, args[1]), 0), 8);
        if (str_eq(s->name, STR("lane_thread_spawn"))) {
            gil_enable(I);
            InterpThread *ts = interp_thread_new(I);
            ts->fi = (u32)x - 1;
            ts->block = y;
            ts->handle = CreateThread(NULL, 16u << 20, interp_thread_main, ts, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
            if (!ts->handle) { interp_fail_at(I, fr->f, in->node, "cannot start a thread"); return; }
            u64 h = (u64)(uintptr_t)ts;
            memcpy(out, &h, 8);
            return;
        }
        if (str_eq(s->name, STR("lane_thread_join"))) {
            InterpThread *ts = (InterpThread *)(uintptr_t)x;
            if (!ts || !ts->handle) { interp_fail_at(I, fr->f, in->node, "cpu.join of a thread that was not started"); return; }
            gil_release(I);
            WaitForSingleObject(ts->handle, INFINITE);
            gil_acquire(I);
            CloseHandle(ts->handle);
            ts->handle = NULL;
            VirtualFree(ts->stack, 0, MEM_RELEASE);
            u32 failed = ts->failed;
            if (failed) {   // the thread's failure, as the joiner's own
                I->failed = true;
                memcpy(I->message, ts->message, sizeof I->message);
            }
            memcpy(out, &failed, 4);
            return;
        }
        // lane_c_callback(fn value, desc): a C function that runs the Lane function.
        gil_enable(I);
        for (LONG k = 0; k < g_interp_cb_count; k++) {
            if (g_interp_cbs[k].fi == (u32)x - 1 && g_interp_cbs[k].I == I) {
                u64 p = (u64)(uintptr_t)g_interp_cb_fns[k];
                memcpy(out, &p, 8);
                return;
            }
        }
        LONG k = InterlockedIncrement(&g_interp_cb_count) - 1;
        if (k >= INTERP_CB_MAX) { interp_fail_at(I, fr->f, in->node, "more than %d C callbacks", INTERP_CB_MAX); return; }
        g_interp_cbs[k].I = I;
        g_interp_cbs[k].fi = (u32)x - 1;
        memcpy(g_interp_cbs[k].desc, (const void *)(uintptr_t)y, sizeof g_interp_cbs[k].desc);
        u64 p = (u64)(uintptr_t)g_interp_cb_fns[k];
        memcpy(out, &p, 8);
        return;
    }
    // std.cpu's atomics: runtime/cpu/lane_os.h, as executables run them.
    if (s->name.len > 12 && memcmp(s->name.ptr, "lane_atomic_", 12) == 0) {
        static const char *ops[] = { "load", "store", "add", "exchange", "cas" };
        Str rest = { s->name.ptr + 12, s->name.len - 12 };
        u32 op = 0;
        for (u32 k = 0; k < 5; k++) {
            i64 l = (i64)strlen(ops[k]);
            if (rest.len == l + 3 && memcmp(rest.ptr, ops[k], (size_t)l) == 0) op = k + 1;
        }
        if (op) {
            u32 bytes = rest.ptr[rest.len - 2] == '6' ? 8 : 4;
            u64 p = 0, a = 0, b = 0;
            u32 order = 0;
            memcpy(&p, lane_ptr(vref(fr, args[0]), 0), 8);
            if (n >= 3) memcpy(&a, lane_ptr(vref(fr, args[1]), 0), bytes);
            if (n >= 4) memcpy(&b, lane_ptr(vref(fr, args[2]), 0), bytes);
            memcpy(&order, lane_ptr(vref(fr, args[n - 1]), 0), 4);
            if (!p || (p & (bytes - 1))) { interp_fail_at(I, fr->f, in->node, "an atomic on a misaligned or null address"); return; }
            u64 r = lane_os_atomic(op - 1, bytes, (void *)(uintptr_t)p, a, b, order);
            if (op - 1 != LANE_ATOMIC_STORE) memcpy(out, &r, bytes);
            return;
        }
    }
    // std.fs and std.os: runtime/cpu/lane_os.h, as executables run them.
    bool is_fs = str_eq(s->name, STR("lane_fs_read")) || str_eq(s->name, STR("lane_fs_write"));
    bool is_os = str_eq(s->name, STR("lane_os_args")) || str_eq(s->name, STR("lane_os_env"));
    if ((is_fs || is_os) && I->comptime) {
        interp_fail_at(I, fr->f, in->node, "std.fs and std.os are not available at compile time");
        return;
    }
    if (str_eq(s->name, STR("lane_fs_read")) && n == 3) {
        HostAlloc ha = { I, arena_param_ptr(I, fr, args[0]) };
        u64 path[2], dst;
        memcpy(path, lane_ptr(vref(fr, args[1]), 0), 16);
        memcpy(&dst, lane_ptr(vref(fr, args[2]), 0), 8);
        u8 *data;
        u64 len;
        u32 e = lane_os_read_file((const char *)(uintptr_t)path[0], path[1], host_alloc, &ha, &data, &len);
        u64 sl[2] = { (u64)(uintptr_t)data, len };
        memcpy((void *)(uintptr_t)dst, sl, 16);
        memcpy(out, &e, 4);
        return;
    }
    if (str_eq(s->name, STR("lane_fs_write")) && n == 2) {
        u64 path[2], data[2];
        memcpy(path, lane_ptr(vref(fr, args[0]), 0), 16);
        memcpy(data, lane_ptr(vref(fr, args[1]), 0), 16);
        u32 e = lane_os_write_file((const char *)(uintptr_t)path[0], path[1], (const u8 *)(uintptr_t)data[0], data[1]);
        memcpy(out, &e, 4);
        return;
    }
    if (str_eq(s->name, STR("lane_os_args")) && n == 1) {
        HostAlloc ha = { I, arena_param_ptr(I, fr, args[0]) };
        LaneOsStr *list = NULL;
        u64 count = 0;
        if (!lane_os_args_from(g_run_argv, g_run_argc, host_alloc, &ha, &list, &count)) { list = NULL; count = 0; }
        u64 sl[2] = { (u64)(uintptr_t)list, count };
        memcpy(out, sl, 16);
        return;
    }
    if (str_eq(s->name, STR("lane_os_env")) && n == 3) {
        HostAlloc ha = { I, arena_param_ptr(I, fr, args[0]) };
        u64 name[2], dst;
        memcpy(name, lane_ptr(vref(fr, args[1]), 0), 16);
        memcpy(&dst, lane_ptr(vref(fr, args[2]), 0), 8);
        u8 *value;
        u64 len;
        u32 found = (u32)lane_os_env_get((const char *)(uintptr_t)name[0], name[1], host_alloc, &ha, &value, &len);
        u64 sl[2] = { (u64)(uintptr_t)value, len };
        memcpy((void *)(uintptr_t)dst, sl, 16);
        memcpy(out, &found, 4);
        return;
    }
    if (str_eq(s->name, STR("lane_arena_release")) && n == 1) {
        HostArena *a = arena_param_ptr(I, fr, args[0]);
        if (a->base) VirtualFree((void *)(uintptr_t)a->base, 0, MEM_RELEASE);
        memset(a, 0, sizeof *a);
        return;
    }
    // std.io: the same output an executable gives (runtime/cpu/lane_cpu.c).
    if (str_eq(s->name, STR("lane_print")) && n == 1) {
        u64 sl[2];
        memcpy(sl, lane_ptr(vref(fr, args[0]), 0), 16);
        if (sl[1]) fwrite((const void *)(uintptr_t)sl[0], 1, (size_t)sl[1], stdout);
        return;
    }
    if ((str_eq(s->name, STR("lane_print_i64")) || str_eq(s->name, STR("lane_print_u64")) || str_eq(s->name, STR("lane_print_f64"))) && n == 1) {
        u64 v;
        memcpy(&v, lane_ptr(vref(fr, args[0]), 0), 8);
        if (s->name.ptr[11] == 'i') printf("%lld", (long long)v);
        else if (s->name.ptr[11] == 'u') printf("%llu", (unsigned long long)v);
        else {
            double d;
            memcpy(&d, &v, 8);
            char buf[64];
            fwrite(buf, 1, (size_t)lane_os_fmt_f64(buf, sizeof buf, d, 0, 9), stdout);
        }
        return;
    }
    if (str_eq(s->name, STR("lane_time_ns")) && n == 0) {
        LARGE_INTEGER f, t;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&t);
        u64 ns = (u64)((double)t.QuadPart * 1e9 / (double)f.QuadPart);
        memcpy(out, &ns, 8);
        return;
    }
    // std.str: floats as text and back (runtime/cpu/lane_os.h).
    if (str_eq(s->name, STR("lane_fmt_f64")) && n == 4) {
        u64 buf[2];
        double v;
        u32 mode, precision;
        memcpy(buf, lane_ptr(vref(fr, args[0]), 0), 16);
        memcpy(&v, lane_ptr(vref(fr, args[1]), 0), 8);
        memcpy(&mode, lane_ptr(vref(fr, args[2]), 0), 4);
        memcpy(&precision, lane_ptr(vref(fr, args[3]), 0), 4);
        u64 len = lane_os_fmt_f64((char *)(uintptr_t)buf[0], buf[1], v, mode, precision);
        memcpy(out, &len, 8);
        return;
    }
    if (str_eq(s->name, STR("lane_parse_f64")) && n == 2) {
        u64 text[2], dst;
        memcpy(text, lane_ptr(vref(fr, args[0]), 0), 16);
        memcpy(&dst, lane_ptr(vref(fr, args[1]), 0), 8);
        double v = 0;
        u32 ok = (u32)lane_os_parse_f64((const char *)(uintptr_t)text[0], text[1], &v);
        if (ok) memcpy((void *)(uintptr_t)dst, &v, 8);
        memcpy(out, &ok, 4);
        return;
    }
    if (str_eq(s->name, STR("lane_pool_create")) && n == 2) {
        u32 threads = 1;   // the interpreter runs dispatches on the calling thread, with no handle
        memset(out, 0, tsize(I, in->type));
        memcpy(out + 8, &threads, 4);
        return;
    }
    if (s->link.len) { exec_ffi(I, fr, in, s, out); return; }
    interp_fail_at(I, fr->f, in->node, "extern function '%.*s' is not available in the interpreter "
                   "(a C function needs @link(\"library\") to say where it is)", (int)s->name.len, s->name.ptr);
}

// ---------------------------------------------------------------------------
// Calls

static void interp_call(Interp *I, u32 fi, const VRef *args, VRef mask, u8 *ret_out);

static u8 *global_address(Interp *I, Frame *fr, IrInst *in) {
    u32 g = in->imm;
    if (g >= I->global_cap) {
        u32 cap = I->m->global_count + 16;
        u8 **mem = arena_array(I->c->arena, u8 *, cap);
        u8 *state = arena_array(I->c->arena, u8, cap);
        if (I->global_cap) {
            memcpy(mem, I->global_mem, sizeof(u8 *) * I->global_cap);
            memcpy(state, I->global_state, I->global_cap);
        }
        I->global_mem = mem;
        I->global_state = state;
        I->global_cap = cap;
    }
    IrGlobal *gl = &I->m->globals[g];
    if (I->global_state[g] == 2) return I->global_mem[g];
    if (I->global_state[g] == 1) {
        interp_fail_at(I, fr->f, in->node, "this global is initialized in terms of itself");
        return I->global_mem[g];
    }
    I->global_state[g] = 1;
    u64 size = tsize(I, gl->type);
    Symbol *sym = I->c->syms[gl->sym];
    if (sym->const_bytes) {   // a constant: computed when it was checked, and read where it is, so a
        I->global_mem[g] = sym->const_bytes;   // slice of it held by another constant outlives this interpreter
        I->global_state[g] = 2;
        return I->global_mem[g];
    }
    I->global_mem[g] = calloc(1, size ? size : 1);
    if (gl->init) {
        VRef none = { 0 };
        interp_call(I, gl->init - 1, NULL, none, I->global_mem[g]);
    }
    I->global_state[g] = 2;
    return I->global_mem[g];
}

// ---------------------------------------------------------------------------
// Gangs as fibers: group_barrier on the CPU.
//
// The gangs of a workgroup that uses group_barrier run on fibers. At a
// barrier a gang yields to the scheduler, which runs every other gang up to
// its barrier before any continues: the GPU's semantics, on one thread.
// Shared by the interpreter and native code.

typedef struct GangFiber {
    void *fiber;
    bool  done;
    u32   gang;
    void (*body)(void *arg, u32 gang);
    void *arg;
} GangFiber;

typedef struct GangScheduler {
    void     *main;
    GangFiber gangs[64];
} GangScheduler;

static GangScheduler *g_gangs;   // while a workgroup with barriers runs

static void gang_yield(void) { if (g_gangs) SwitchToFiber(g_gangs->main); }

static void WINAPI gang_fiber_main(void *p) {
    GangFiber *g = p;
    g->body(g->arg, g->gang);
    g->done = true;
    SwitchToFiber(g_gangs->main);
}

// Runs body(arg, g) for gangs 0..count-1. `before(arg, g)` and
// `after(arg, g)` swap in and out whatever state is per gang.
static void run_gangs(u32 count, void (*body)(void *, u32), void (*before)(void *, u32), void (*after)(void *, u32), void *arg) {
    GangScheduler sched;
    memset(&sched, 0, sizeof sched);
    bool converted = false;
    if (IsThreadAFiber()) sched.main = GetCurrentFiber();
    else { sched.main = ConvertThreadToFiberEx(NULL, FIBER_FLAG_FLOAT_SWITCH); converted = true; }
    GangScheduler *saved = g_gangs;
    g_gangs = &sched;
    for (u32 g = 0; g < count && g < 64; g++) {
        sched.gangs[g] = (GangFiber){ NULL, false, g, body, arg };
        sched.gangs[g].fiber = CreateFiberEx(64 * 1024, 4 << 20, FIBER_FLAG_FLOAT_SWITCH, gang_fiber_main, &sched.gangs[g]);
    }
    u32 remaining = count;
    while (remaining) {
        // One round: every gang runs to its next barrier (or its end).
        for (u32 g = 0; g < count; g++) {
            if (sched.gangs[g].done) continue;
            before(arg, g);
            SwitchToFiber(sched.gangs[g].fiber);
            after(arg, g);
            if (sched.gangs[g].done) remaining--;
        }
    }
    for (u32 g = 0; g < count; g++) DeleteFiber(sched.gangs[g].fiber);
    g_gangs = saved;
    if (converted) ConvertFiberToThread();
}

static bool kernel_uses_barrier(IrFunc *k) {
    for (IrValue v = 1; v < k->inst_count; v++) if (k->insts[v].op == IR_BARRIER) return true;
    return false;
}

// Per-gang interpreter state for run_gangs.
typedef struct InterpGangs {
    Interp     *I;
    u32         fi;
    VRef       *vals;
    KernelCtx  *ctx;
    u32         group_lanes;
    u8         *stacks[64];
    u64         tops[64];
    u32         depths[64];
    u8          masks[64][64];
    u8         *main_stack;
    u64         main_top;
} InterpGangs;

static void interp_gang_body(void *p, u32 g) {
    InterpGangs *G = p;
    VRef m = { G->masks[g], 1 };
    interp_call(G->I, G->fi, G->vals, m, NULL);
}

static void interp_gang_before(void *p, u32 g) {
    InterpGangs *G = p;
    G->I->stack = G->stacks[g];
    G->I->stack_top = G->tops[g];
    G->I->depth = G->depths[g];
    G->ctx->subgroup = g;
}

static void interp_gang_after(void *p, u32 g) {
    InterpGangs *G = p;
    G->tops[g] = G->I->stack_top;
    G->depths[g] = G->I->depth;
    G->I->stack = G->main_stack;
    G->I->stack_top = G->main_top;
}

static void exec_dispatch_cpu(Interp *I, Frame *fr, IrInst *in) {
    u32 *args = ir_list_items(fr->f, in->list);
    u32 n = ir_list_count(fr->f, in->list);
    IrFunc *k = I->m->fns[in->imm];
    // The count is grid points per dimension: u32, u32x2 or u32x3.
    u32 count[3] = { 1, 1, 1 };
    TypeId count_type = fr->f->insts[args[0]].type;
    u32 count_dims = count_of(I, count_type);
    for (u32 d = 0; d < count_dims && d < 3; d++) memcpy(&count[d], lane_ptr(vref(fr, args[0]), 0) + 4 * d, 4);
    VRef vals[64];
    for (u32 i = 1; i < n && i < 65; i++) vals[i - 1] = vref(fr, args[i]);
    KernelCtx ctx = {0};
    for (u32 d = 0; d < 3; d++) {
        ctx.group_size[d] = k->group[d] ? k->group[d] : 1;
        ctx.group_count[d] = (count[d] + ctx.group_size[d] - 1) / ctx.group_size[d];
    }
    u32 group_lanes = ctx.group_size[0] * ctx.group_size[1] * ctx.group_size[2];
    ctx.gangs = (group_lanes + I->lanes - 1) / I->lanes;
    ctx.shared = k->shared_size ? calloc(1, k->shared_size) : NULL;
    KernelCtx *saved = I->kernel;
    I->kernel = &ctx;
    u8 mask[64];
    u32 total_groups = ctx.group_count[0] * ctx.group_count[1] * ctx.group_count[2];
    bool fibers = ctx.gangs > 1 && kernel_uses_barrier(k);
    if (fibers && ctx.gangs > 64) { interp_fail_at(I, fr->f, in->node, "a workgroup of more than 64 gangs with group_barrier"); fibers = false; }
    InterpGangs *gs = NULL;
    if (fibers) {
        // Each gang gets a stack of its own: their frames live at the same time.
        gs = calloc(1, sizeof *gs);
        gs->I = I;
        gs->fi = in->imm;
        gs->vals = vals;
        gs->ctx = &ctx;
        gs->main_stack = I->stack;
        gs->main_top = I->stack_top;
        for (u32 g = 0; g < ctx.gangs; g++) {
            gs->stacks[g] = VirtualAlloc(NULL, 4 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            for (u32 l = 0; l < I->lanes; l++) gs->masks[g][l] = g * I->lanes + l < group_lanes;
        }
    }
    for (u32 gi = 0; gi < total_groups && !I->failed; gi++) {
        ctx.group_id[0] = gi % ctx.group_count[0];
        ctx.group_id[1] = (gi / ctx.group_count[0]) % ctx.group_count[1];
        ctx.group_id[2] = gi / (ctx.group_count[0] * ctx.group_count[1]);
        if (ctx.shared) memset(ctx.shared, 0, k->shared_size);
        if (fibers) {
            u64 saved_stack_size = I->stack_size;
            I->stack_size = 4 << 20;
            for (u32 g = 0; g < ctx.gangs; g++) { gs->tops[g] = 0; gs->depths[g] = I->depth; }
            run_gangs(ctx.gangs, interp_gang_body, interp_gang_before, interp_gang_after, gs);
            I->stack_size = saved_stack_size;
            continue;
        }
        for (u32 g = 0; g < ctx.gangs && !I->failed; g++) {
            ctx.subgroup = g;
            for (u32 l = 0; l < I->lanes; l++) mask[l] = g * I->lanes + l < group_lanes;
            VRef m = { mask, 1 };
            interp_call(I, in->imm, vals, m, NULL);
        }
    }
    if (gs) {
        for (u32 g = 0; g < ctx.gangs; g++) VirtualFree(gs->stacks[g], 0, MEM_RELEASE);
        free(gs);
    }
    I->kernel = saved;
    free(ctx.shared);
}

static void kernel_id(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    KernelCtx *k = I->kernel;
    if (!k) { interp_fail_at(I, fr->f, in->node, "kernel built-ins need a dispatch"); return; }
    for (u32 l = 0; l < lanes_of(I, in); l++) {
        u32 v[3] = { 0, 0, 0 };
        u32 linear = k->subgroup * I->lanes + l;
        u32 local[3] = { linear % k->group_size[0], (linear / k->group_size[0]) % k->group_size[1],
                         linear / (k->group_size[0] * k->group_size[1]) };
        for (u32 d = 0; d < 3; d++) {
            switch (in->op) {
            case IR_LOCAL_ID:    v[d] = local[d]; break;
            case IR_GLOBAL_ID:   v[d] = k->group_id[d] * k->group_size[d] + local[d]; break;
            case IR_GROUP_ID:    v[d] = k->group_id[d]; break;
            case IR_GROUP_COUNT: v[d] = k->group_count[d]; break;
            }
        }
        memcpy(out + 12 * l, v, 12);
    }
}

// Moves control from block `from` to block `to`: assigns the target's phis
// from the edge's values, all at once.
static void enter_block(Interp *I, Frame *fr, u32 from, u32 to) {
    IrFunc *f = fr->f;
    IrBlock *b = &f->blocks[to];
    if (!b->phi_count) return;
    u32 pred = 0;
    while (pred < b->pred_count && b->preds[pred] != from) pred++;
    u64 total = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        total += (u64)fr->lay->size[p] * (f->insts[p].varying ? I->lanes : 1);
    }
    u8 *tmp = I->stack + I->stack_top;
    if (I->stack_top + total > I->stack_size) { interp_fail_at(I, f, 0, "interpreter stack overflow"); return; }
    u64 off = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        IrValue src = ir_list_items(f, f->insts[p].list)[pred];
        u64 sz = fr->lay->size[p];
        copy_value(I, tmp + off, f->insts[p].varying, vref(fr, src), sz);
        off += sz * (f->insts[p].varying ? I->lanes : 1);
    }
    off = 0;
    for (u32 i = 0; i < b->phi_count; i++) {
        IrValue p = b->insts[i];
        u64 sz = (u64)fr->lay->size[p] * (f->insts[p].varying ? I->lanes : 1);
        memcpy(fr->base + fr->lay->offset[p], tmp + off, sz);
        off += sz;
    }
}

// ---------------------------------------------------------------------------
// Textures and samplers: indices into one table, as on the GPU (bindless).
// Texels are kept in their Lane layout; out-of-range loads give zero and
// out-of-range stores are dropped, on every target.

typedef struct LaneTexture {
    u32    dims, size[3];
    TypeId texel;
    u32    texel_size;
    u8    *data;
} LaneTexture;

typedef struct LaneSampler {
    u8 filter, wrap;   // gpu.Filter, gpu.Wrap
    u8 compare;        // a compare sampler (sample_cmp_lod, gather4_cmp)
    u8 compare_op;     // gpu.Compare (Vulkan's order)
} LaneSampler;

static LaneTexture g_textures[4096];
static u32         g_texture_count;
static LaneSampler g_samplers[256];
static u32         g_sampler_count;

static void textures_reset(void) {
    for (u32 i = 0; i < g_texture_count; i++) free(g_textures[i].data);
    g_texture_count = 0;
    g_sampler_count = 0;
}

static u64 texture_bytes(LaneTexture *t) { return (u64)t->size[0] * t->size[1] * t->size[2] * t->texel_size; }

// The texel at integer coordinates, or NULL when they are out of range.
static u8 *texel_at(LaneTexture *t, const i64 *p) {
    u64 at = 0, stride = 1;
    for (u32 d = 0; d < t->dims; d++) {
        if (p[d] < 0 || (u64)p[d] >= t->size[d]) return NULL;
        at += (u64)p[d] * stride;
        stride *= t->size[d];
    }
    return t->data + at * t->texel_size;
}

static i64 wrap_coord(i64 i, i64 n, u8 wrap) {
    if (wrap == 0) return ((i % n) + n) % n;                        // repeat
    if (wrap == 1) return i < 0 ? 0 : i >= n ? n - 1 : i;           // clamp
    i64 m = ((i % (2 * n)) + 2 * n) % (2 * n);                      // mirror
    return m < n ? m : 2 * n - 1 - m;
}

// The texels filtering reads at normalized coordinates u, and their weights:
// nearest, the texel containing the point; linear, the 2^dims texels around it
// (texel centres at +0.5), tap bit d choosing the upper texel in dimension d.
static u32 texture_footprint(LaneTexture *t, LaneSampler *s, bool linear, const double *u, u8 **texels, double *w) {
    i64 base[3] = { 0, 0, 0 };
    double frac[3] = { 0, 0, 0 };
    for (u32 d = 0; d < t->dims; d++) {
        double x = u[d] * t->size[d];
        if (!linear) { base[d] = (i64)floor(x); }
        else { x -= 0.5; base[d] = (i64)floor(x); frac[d] = x - floor(x); }
    }
    u32 taps = linear ? 1u << t->dims : 1;
    for (u32 tap = 0; tap < taps; tap++) {
        i64 p[3] = { 0, 0, 0 };
        w[tap] = 1.0;
        for (u32 d = 0; d < t->dims; d++) {
            u32 hi = (tap >> d) & 1;
            p[d] = wrap_coord(base[d] + hi, t->size[d], s->wrap);
            if (linear) w[tap] *= hi ? frac[d] : 1.0 - frac[d];
        }
        texels[tap] = texel_at(t, p);
    }
    return taps;
}

// Filters texture t at normalized coordinates u with sampler s, writing a
// texel (memory layout) to out. Shared by the interpreter and native code.
static void sample_texture(Interp *I, LaneTexture *t, LaneSampler *s, const double *u, u8 *out) {
    TypeId es = type_kind(I->t, t->texel) == TY_VECTOR ? type_get(I->t, t->texel)->elem : t->texel;
    Sc ts = scalar_of(I, es);
    u32 comps = t->texel_size / 4;
    double acc[4] = { 0, 0, 0, 0 }, w[8];
    u8 *texels[8];
    u32 taps = texture_footprint(t, s, s->filter != 0, u, texels, w);
    for (u32 tap = 0; tap < taps; tap++) {
        for (u32 c2 = 0; c2 < comps && texels[tap]; c2++) acc[c2] += w[tap] * rd_float(texels[tap] + 4 * c2, ts);
    }
    for (u32 c2 = 0; c2 < comps; c2++) wr_float(out + 4 * c2, ts, acc[c2]);
}

// A depth comparison, as a compare sampler makes it: ref (the reference) against
// the texel's value d, 1 when it passes.
static float compare_depth(const LaneSampler *s, float ref, float d) {
    switch (s->compare_op) {
    case 0: return 0.0f;                    // never
    case 1: return ref < d ? 1.0f : 0.0f;   // less
    case 2: return ref == d ? 1.0f : 0.0f;
    case 3: return ref <= d ? 1.0f : 0.0f;
    case 4: return ref > d ? 1.0f : 0.0f;
    case 5: return ref != d ? 1.0f : 0.0f;
    case 6: return ref >= d ? 1.0f : 0.0f;
    default: return 1.0f;                   // always
    }
}

// sample_cmp_lod: each texel of the filter's footprint compared with ref, then
// filtered (percentage-closer filtering). t holds f32 texels.
static float sample_compare(LaneTexture *t, LaneSampler *s, const double *u, float ref) {
    double w[8], acc = 0.0;
    u8 *texels[8];
    u32 taps = texture_footprint(t, s, s->filter != 0, u, texels, w);
    for (u32 tap = 0; tap < taps; tap++) {
        float d = 0.0f;
        if (texels[tap]) memcpy(&d, texels[tap], 4);
        acc += w[tap] * compare_depth(s, ref, d);
    }
    return (float)acc;
}

// gather4 / gather4_cmp on a 2-D texture: the four texels of the bilinear
// footprint in Vulkan's order, (i0, j1) (i1, j1) (i1, j0) (i0, j0). Writes four
// 4-byte values: component `comp` of each texel, or (cmp) each one's comparison
// with ref as an f32.
static void gather_texture(LaneTexture *t, LaneSampler *s, const double *u, u32 comp, bool cmp, float ref, u8 *out) {
    double w[8];
    u8 *texels[8];
    texture_footprint(t, s, true, u, texels, w);
    static const u32 order[4] = { 2, 3, 1, 0 };   // tap bits: x is bit 0, y is bit 1
    for (u32 k = 0; k < 4; k++) {
        u8 *tx = texels[order[k]];
        if (cmp) {
            float d = 0.0f;
            if (tx) memcpy(&d, tx, 4);
            float r = compare_depth(s, ref, d);
            memcpy(out + 4 * k, &r, 4);
        } else if (tx) {
            memcpy(out + 4 * k, tx + 4 * comp, 4);
        } else {
            memset(out + 4 * k, 0, 4);
        }
    }
}

static LaneTexture *texture_of(Interp *I, Frame *fr, IrInst *in, IrValue v, u32 lane) {
    u32 index;
    memcpy(&index, lane_ptr(vref(fr, v), lane), 4);
    if (index >= g_texture_count) {
        interp_fail_at(I, fr->f, in->node, "texture %u does not exist", index);
        return NULL;
    }
    return &g_textures[index];
}

static bool exec_texture(Interp *I, Frame *fr, IrInst *in, u8 *out) {
    IrFunc *f = fr->f;
    u32 *args = ir_list_items(f, in->list);
    u32 n = ir_list_count(f, in->list);
    u32 nl = lanes_of(I, in);
    switch (in->imm) {
    case B_GPU_TEXTURE1D: case B_GPU_TEXTURE2D: case B_GPU_TEXTURE3D: {
        if (g_texture_count == ARRAY_COUNT(g_textures)) { interp_fail_at(I, f, in->node, "too many textures"); return true; }
        const Type *tt = type_get(I->t, in->type);
        LaneTexture *t = &g_textures[g_texture_count];
        t->dims = in->imm == B_GPU_TEXTURE1D ? 1 : in->imm == B_GPU_TEXTURE2D ? 2 : 3;
        t->size[0] = t->size[1] = t->size[2] = 1;
        for (u32 d = 0; d < t->dims && d < n; d++) memcpy(&t->size[d], lane_ptr(vref(fr, args[d]), 0), 4);
        t->texel = tt->elem;
        t->texel_size = (u32)tsize(I, tt->elem);
        if (texture_bytes(t) > (1ull << 30) || !texture_bytes(t)) {
            interp_fail_at(I, f, in->node, "a texture of %ux%ux%u texels is empty or too large", t->size[0], t->size[1], t->size[2]);
            return true;
        }
        t->data = calloc(1, texture_bytes(t));
        u32 index = g_texture_count++;
        memcpy(out, &index, 4);
        return true;
    }
    case B_GPU_SAMPLER: {
        if (g_sampler_count == ARRAY_COUNT(g_samplers)) { interp_fail_at(I, f, in->node, "too many samplers"); return true; }
        LaneSampler *s = &g_samplers[g_sampler_count];
        s->filter = *lane_ptr(vref(fr, args[0]), 0);
        s->wrap = *lane_ptr(vref(fr, args[1]), 0);
        s->compare = n == 3;
        s->compare_op = n == 3 ? *lane_ptr(vref(fr, args[2]), 0) : 0;
        u32 index = g_sampler_count++;
        memcpy(out, &index, 4);
        return true;
    }
    case B_LOAD: case B_STORE: {
        TypeId ct = f->insts[args[1]].type;
        Sc cs = scalar_of(I, elem_of(I, ct));
        u32 cn = count_of(I, ct);
        u32 lanes = in->op == IR_INTRINSIC && in->imm == B_STORE ? I->lanes : nl;
        for (u32 k = 0; k < lanes; k++) {
            if (in->imm == B_STORE && !lane_on(fr, in->c, k)) continue;
            if (in->imm == B_STORE && k > 0 && !f->insts[args[0]].varying && !f->insts[args[1]].varying && !f->insts[args[2]].varying) break;
            LaneTexture *t = texture_of(I, fr, in, args[0], k);
            if (!t) return true;
            i64 p[3] = { 0, 0, 0 };
            const u8 *cp = lane_ptr(vref(fr, args[1]), k);
            for (u32 d = 0; d < cn && d < 3; d++) p[d] = rd_int(cp + d * cs.size, cs);
            u8 *texel = texel_at(t, p);
            if (in->imm == B_LOAD) {
                if (texel) memcpy(out + (u64)t->texel_size * k, texel, t->texel_size);
                else memset(out + (u64)t->texel_size * k, 0, t->texel_size);
            } else if (texel) {
                memcpy(texel, lane_ptr(vref(fr, args[2]), k), t->texel_size);
            }
        }
        return true;
    }
    case B_SAMPLE_LOD: {
        TypeId ct = f->insts[args[2]].type;
        Sc cs = scalar_of(I, elem_of(I, ct));
        u32 cn = count_of(I, ct);
        for (u32 k = 0; k < nl; k++) {
            LaneTexture *t = texture_of(I, fr, in, args[0], k);
            if (!t) return true;
            u32 si;
            memcpy(&si, lane_ptr(vref(fr, args[1]), k), 4);
            if (si >= g_sampler_count) { interp_fail_at(I, f, in->node, "sampler %u does not exist", si); return true; }
            LaneSampler *s = &g_samplers[si];
            if (s->compare) {
                interp_fail_at(I, f, in->node, "sample_lod with a compare sampler (use sample_cmp_lod)");
                return true;
            }
            const u8 *cp = lane_ptr(vref(fr, args[2]), k);
            double u[3] = { 0, 0, 0 };
            for (u32 d = 0; d < cn && d < 3; d++) u[d] = rd_float(cp + d * cs.size, cs);
            sample_texture(I, t, s, u, out + (u64)t->texel_size * k);
        }
        return true;
    }
    case B_SAMPLE_CMP_LOD: case B_GATHER4: case B_GATHER4_CMP: {
        // ref (or gather4's component) is args[3]; sample_cmp_lod's level is ignored,
        // like sample_lod's (textures here have one level).
        TypeId ct = f->insts[args[2]].type;
        Sc cs = scalar_of(I, elem_of(I, ct));
        u32 cn = count_of(I, ct);
        bool cmp = in->imm != B_GATHER4;
        u32 out_size = in->imm == B_SAMPLE_CMP_LOD ? 4 : 16;
        for (u32 k = 0; k < nl; k++) {
            LaneTexture *t = texture_of(I, fr, in, args[0], k);
            if (!t) return true;
            u32 si;
            memcpy(&si, lane_ptr(vref(fr, args[1]), k), 4);
            if (si >= g_sampler_count) { interp_fail_at(I, f, in->node, "sampler %u does not exist", si); return true; }
            LaneSampler *s = &g_samplers[si];
            if (cmp && !s->compare) {
                interp_fail_at(I, f, in->node, "%s needs a compare sampler: gpu.sampler(filter, wrap, compare)",
                               builtin_info[in->imm].name);
                return true;
            }
            if (!cmp && s->compare) {
                interp_fail_at(I, f, in->node, "gather4 with a compare sampler (it only works with gather4_cmp and sample_cmp)");
                return true;
            }
            const u8 *cp = lane_ptr(vref(fr, args[2]), k);
            double u[3] = { 0, 0, 0 };
            for (u32 d = 0; d < cn && d < 3; d++) u[d] = rd_float(cp + d * cs.size, cs);
            u32 x3;
            memcpy(&x3, lane_ptr(vref(fr, args[3]), k), 4);
            float ref;
            memcpy(&ref, &x3, 4);
            u8 *o = out + (u64)out_size * k;
            if (in->imm == B_SAMPLE_CMP_LOD) {
                float r = sample_compare(t, s, u, ref);
                memcpy(o, &r, 4);
            } else {
                gather_texture(t, s, u, x3, cmp, ref, o);
            }
        }
        return true;
    }
    default:
        return false;
    }
}

// One atomic read-modify-write (IR_ATOMIC's ATOM_*): the old value.
static u64 interp_atomic(u32 op, u32 bytes, bool sg, void *p, u64 x, u64 y) {
    if (op == ATOM_ADD) return lane_os_atomic(LANE_ATOMIC_ADD, bytes, p, x, 0, LANE_ORDER_SEQ_CST);
    if (op == ATOM_EXCHANGE) return lane_os_atomic(LANE_ATOMIC_EXCHANGE, bytes, p, x, 0, LANE_ORDER_SEQ_CST);
    if (op == ATOM_CAS) return lane_os_atomic(LANE_ATOMIC_CAS, bytes, p, x, y, LANE_ORDER_SEQ_CST);
    u64 m = bytes == 8 ? ~0ull : 0xFFFFFFFFull;
    for (;;) {
        u64 old = lane_os_atomic(LANE_ATOMIC_LOAD, bytes, p, 0, 0, LANE_ORDER_SEQ_CST) & m;
        u64 nv;
        i64 so = bytes == 8 ? (i64)old : (i64)(i32)(u32)old, sx = bytes == 8 ? (i64)x : (i64)(i32)(u32)x;
        switch (op) {
        case ATOM_MIN: nv = sg ? (so < sx ? old : x) : (old < (x & m) ? old : x); break;
        case ATOM_MAX: nv = sg ? (so > sx ? old : x) : (old > (x & m) ? old : x); break;
        case ATOM_AND: nv = old & x; break;
        case ATOM_OR:  nv = old | x; break;
        default:       nv = old ^ x; break;
        }
        if ((lane_os_atomic(LANE_ATOMIC_CAS, bytes, p, old, nv & m, LANE_ORDER_SEQ_CST) & m) == old) return old;
    }
}

static void run(Interp *I, Frame *fr, const VRef *args, VRef mask, u8 *ret_out) {
    IrFunc *f = fr->f;
    u32 block = 0;
    for (;;) {
        IrBlock *b = &f->blocks[block];
        u32 next = UINT32_MAX;
        for (u32 i = b->phi_count; i < b->count && next == UINT32_MAX; i++) {
            if (I->failed) return;
            if (g_gil.on && ++g_gil.tick >= 4096) gil_yield(I);
            if (I->comptime && !I->fuel--) {
                I->out_of_fuel = true;
                interp_fail_at(I, f, f->insts[b->insts[i]].node,
                               "out of fuel after 10 million instructions; is this loop meant to end?");
                return;
            }
            IrValue v = b->insts[i];
            IrInst *in = &f->insts[v];
            u8 *out = fr->base + fr->lay->offset[v];
            u32 size = fr->lay->size[v];
            u32 nl = lanes_of(I, in);
            switch ((IrOp)in->op) {
            case IR_NOP: case IR_UNDEF: case IR_PHI: case IR_BARRIER:
                if (in->op == IR_BARRIER) gang_yield();   // the other gangs catch up (a no-op for one gang)
                break;
            case IR_STAGE_IN: case IR_DEMOTE:
                interp_fail_at(I, f, in->node, "vertex and fragment stages run only on the GPU");
                break;
            case IR_CONST:
                for (u32 k = 0; k < nl; k++) memcpy(out + (u64)size * k, &f->consts[in->imm], size);
                break;
            case IR_PARAM:
                copy_value(I, out, in->varying, args[in->imm], size);
                break;
            case IR_ENTRY_MASK:
                if (mask.p) copy_value(I, out, true, mask, 1);
                else memset(out, 1, I->lanes);
                break;
            case IR_LANE_ID:
                for (u32 k = 0; k < nl; k++) { u32 x = k; memcpy(out + 4 * k, &x, 4); }
                break;
            case IR_LANE_COUNT: memcpy(out, &I->lanes, 4); break;
            case IR_SUBGROUP_ID:
                if (!I->kernel) { interp_fail_at(I, f, in->node, "kernel built-ins need a dispatch"); break; }
                memcpy(out, &I->kernel->subgroup, 4);
                break;
            case IR_GLOBAL_ID: case IR_LOCAL_ID: case IR_GROUP_ID: case IR_GROUP_COUNT:
                kernel_id(I, fr, in, out);
                break;
            case IR_ADD: case IR_SUB: case IR_MUL: case IR_DIV: case IR_REM: case IR_SAT_ADD: case IR_SAT_SUB:
            case IR_SAT_MUL: case IR_AND: case IR_OR: case IR_XOR: case IR_SHL: case IR_SHR: case IR_EQ: case IR_NE:
            case IR_LT: case IR_LE: case IR_GT: case IR_GE:
                exec_binary(I, fr, in, out);
                break;
            case IR_NEG: case IR_NOT:
                exec_unary(I, fr, in, out);
                break;
            case IR_MATMUL: {
                TypeId at = f->insts[in->a].type, bt = f->insts[in->b].type;
                const Type ta = *type_get(I->t, at), tb = *type_get(I->t, bt);
                Sc s = scalar_of(I, ta.elem);
                // A vector on the left is one row; on the right, one column.
                u32 a_rows = ta.kind == TY_MATRIX ? ta.bits : 1, a_cols = (u32)ta.count;
                u32 b_rows = tb.kind == TY_MATRIX ? tb.bits : (u32)tb.count, b_cols = tb.kind == TY_MATRIX ? (u32)tb.count : 1;
                VRef A = vref(fr, in->a), B = vref(fr, in->b);
                u32 rsize = (u32)tsize(I, in->type);
                for (u32 k = 0; k < nl; k++) {
                    const u8 *pa = lane_ptr(A, k), *pb = lane_ptr(B, k);
                    u8 *pr = out + (u64)rsize * k;
                    // Column-major: element (row r, column c) of an R-row matrix is at c * R + r.
                    for (u32 c = 0; c < b_cols; c++) {
                        for (u32 r = 0; r < a_rows; r++) {
                            double acc = 0;
                            for (u32 j = 0; j < a_cols; j++) {
                                double x = rd_float(pa + (u64)(j * a_rows + r) * s.size, s);
                                double y = rd_float(pb + (u64)(c * b_rows + j) * s.size, s);
                                double prod = x * y;
                                if (s.bits == 32) prod = (double)ftz((float)prod);
                                acc += prod;
                                if (s.bits == 32) acc = (double)ftz((float)acc);
                            }
                            wr_float(pr + (u64)(c * a_rows + r) * s.size, s, acc);
                        }
                    }
                }
            } break;
            case IR_CONVERT:
                exec_convert(I, fr, in, out);
                break;
            case IR_BITCAST: {
                TypeId at = f->insts[in->a].type;
                Sc fs = scalar_of(I, at), ts = scalar_of(I, in->type);
                VRef A = vref(fr, in->a);
                bool int_like = (fs.k == SC_INT || fs.k == SC_BOOL) && (ts.k == SC_INT || ts.k == SC_BOOL);
                for (u32 k = 0; k < nl; k++) {
                    if (int_like) {
                        u64 raw = (u64)rd_int(lane_ptr(A, k), fs) & int_max_u(fs.bits);
                        if (ts.k == SC_BOOL) out[k] = raw != 0;
                        else wr_int(out + (u64)size * k, ts, (i64)raw);
                    } else {
                        u64 n = tsize(I, at);
                        memset(out + (u64)size * k, 0, size);
                        memcpy(out + (u64)size * k, lane_ptr(A, k), n < size ? n : size);
                    }
                }
            } break;
            case IR_SPLAT: {
                VRef A = vref(fr, in->a);
                u64 es = tsize(I, f->insts[in->a].type);
                u32 E = count_of(I, in->type);
                for (u32 k = 0; k < nl; k++) for (u32 e = 0; e < E; e++) memcpy(out + (u64)size * k + es * e, lane_ptr(A, k), es);
            } break;
            case IR_BITS_GET: case IR_BITS_SET: {
                Sc sb = scalar_of(I, f->insts[in->a].type);
                VRef A = vref(fr, in->a);
                IrValue offv = in->op == IR_BITS_GET ? in->b : in->c;
                Sc so = scalar_of(I, f->insts[offv].type);
                VRef O = vref(fr, offv);
                u64 wmask = int_max_u(in->imm);
                Sc sr = scalar_of(I, in->type);
                for (u32 k = 0; k < nl; k++) {
                    u64 base = (u64)rd_int(lane_ptr(A, k), sb) & int_max_u(sb.bits);
                    u64 off = (u64)rd_int(lane_ptr(O, k), so);
                    if (in->op == IR_BITS_GET) {
                        u64 r = off >= 64 ? 0 : (base >> off) & wmask;
                        wr_int(out + (u64)size * k, sr, (i64)r);
                    } else {
                        Sc sx = scalar_of(I, f->insts[in->b].type);
                        u64 x = (u64)rd_int(lane_ptr(vref(fr, in->b), k), sx) & wmask;
                        u64 m = off >= 64 ? 0 : wmask << off;
                        u64 r = (base & ~m) | ((off >= 64 ? 0 : x << off) & m);
                        wr_int(out + (u64)size * k, sr, (i64)r);
                    }
                }
            } break;
            case IR_CONCAT: {
                u32 *items = ir_list_items(f, in->list);
                u32 n = ir_list_count(f, in->list);
                Sc sr = scalar_of(I, in->type);
                for (u32 k = 0; k < nl; k++) {
                    u64 r = 0;
                    for (u32 j = 0; j < n; j++) {
                        Sc s = scalar_of(I, f->insts[items[j]].type);
                        u64 x = (u64)rd_int(lane_ptr(vref(fr, items[j]), k), s) & int_max_u(s.bits);
                        r = (s.bits >= 64 ? 0 : r << s.bits) | x;
                    }
                    wr_int(out + (u64)size * k, sr, (i64)r);
                }
            } break;
            case IR_EXTRACT: case IR_INSERT: {
                TypeId agg = f->insts[in->a].type;
                u64 off;
                TypeId mt;
                member_of(I, agg, in->imm, &off, &mt);
                u64 ms = tsize(I, mt);
                VRef A = vref(fr, in->a);
                for (u32 k = 0; k < nl; k++) {
                    if (in->op == IR_EXTRACT) {
                        memcpy(out + (u64)size * k, lane_ptr(A, k) + off, ms);
                    } else {
                        memcpy(out + (u64)size * k, lane_ptr(A, k), size);
                        memcpy(out + (u64)size * k + off, lane_ptr(vref(fr, in->b), k), ms);
                    }
                }
            } break;
            case IR_EXTRACT_DYN: case IR_INSERT_DYN: {
                TypeId agg = f->insts[in->a].type;
                u32 count = member_count(I, agg);
                VRef A = vref(fr, in->a);
                u64 aggsize = tsize(I, agg);
                for (u32 k = 0; k < nl; k++) {
                    bool neg;
                    u64 idx = rd_index(I, fr, in->b, k, &neg);
                    u64 off;
                    TypeId mt;
                    member_of(I, agg, 0, &off, &mt);
                    u64 ms = tsize(I, mt);
                    bool ok = !neg && idx < count;
                    if (in->op == IR_EXTRACT_DYN) {
                        if (ok) memcpy(out + (u64)size * k, lane_ptr(A, k) + idx * ms, ms);
                        else memset(out + (u64)size * k, 0, ms);
                    } else {
                        memcpy(out + (u64)size * k, lane_ptr(A, k), aggsize);
                        if (ok) memcpy(out + (u64)size * k + idx * ms, lane_ptr(vref(fr, in->c), k), ms);
                    }
                }
            } break;
            case IR_MAKE: {
                u32 *items = ir_list_items(f, in->list);
                u32 n = ir_list_count(f, in->list);
                for (u32 k = 0; k < nl; k++) {
                    memset(out + (u64)size * k, 0, size);
                    for (u32 j = 0; j < n; j++) {
                        u64 off;
                        TypeId mt;
                        member_of(I, in->type, j, &off, &mt);
                        if (items[j]) memcpy(out + (u64)size * k + off, lane_ptr(vref(fr, items[j]), k), tsize(I, mt));
                    }
                }
            } break;
            case IR_SWIZZLE: {
                TypeId at = f->insts[in->a].type;
                u64 es = tsize(I, type_get(I->t, at)->elem);
                u32 count = in->imm & 15;
                VRef A = vref(fr, in->a);
                for (u32 k = 0; k < nl; k++) {
                    for (u32 j = 0; j < count; j++) {
                        u32 comp = (in->imm >> (4 + 2 * j)) & 3;
                        memcpy(out + (u64)size * k + es * j, lane_ptr(A, k) + es * comp, es);
                    }
                }
            } break;
            case IR_SELECT: {
                TypeId mt = f->insts[in->a].type;
                VRef M = vref(fr, in->a), X = vref(fr, in->b), Y = vref(fr, in->c);
                bool elementwise = type_kind(I->t, mt) == TY_VECTOR;
                u64 es = elementwise ? tsize(I, elem_of(I, in->type)) : size;
                u32 E = elementwise ? count_of(I, mt) : 1;
                for (u32 k = 0; k < nl; k++) {
                    for (u32 e = 0; e < E; e++) {
                        bool m = lane_ptr(M, k)[e] != 0;
                        memcpy(out + (u64)size * k + es * e, (m ? lane_ptr(X, k) : lane_ptr(Y, k)) + es * e, es);
                    }
                }
            } break;
            case IR_SLICE_MAKE: {
                VRef P = vref(fr, in->a), N = vref(fr, in->b);
                for (u32 k = 0; k < nl; k++) {
                    memcpy(out + 16 * k, lane_ptr(P, k), 8);
                    memcpy(out + 16 * k + 8, lane_ptr(N, k), 8);
                }
            } break;
            case IR_SLICE_PTR: case IR_SLICE_LEN: {
                VRef S = vref(fr, in->a);
                for (u32 k = 0; k < nl; k++) memcpy(out + 8 * k, lane_ptr(S, k) + (in->op == IR_SLICE_LEN ? 8 : 0), 8);
            } break;
            case IR_ELEM_ADDR: {
                u64 es = tsize(I, type_get(I->t, in->type)->elem);
                VRef P = vref(fr, in->a);
                for (u32 k = 0; k < nl; k++) {
                    bool neg;
                    u64 idx = rd_index(I, fr, in->b, k, &neg);
                    u64 p;
                    memcpy(&p, lane_ptr(P, k), 8);
                    p += idx * es;
                    memcpy(out + 8 * k, &p, 8);
                }
            } break;
            case IR_FIELD_ADDR: {
                VRef P = vref(fr, in->a);
                for (u32 k = 0; k < nl; k++) {
                    u64 p;
                    memcpy(&p, lane_ptr(P, k), 8);
                    p += in->imm;
                    memcpy(out + 8 * k, &p, 8);
                }
            } break;
            case IR_LOAD: {
                VRef P = vref(fr, in->a);
                if (!in->varying) {
                    if (in->c && !any_on(I, fr, in->c)) break;
                    u64 p;
                    memcpy(&p, P.p, 8);
                    memcpy(out, (void *)(uintptr_t)p, size);
                    break;
                }
                for (u32 k = 0; k < nl; k++) {
                    if (!lane_on(fr, in->c, k)) continue;
                    u64 p;
                    memcpy(&p, lane_ptr(P, k), 8);
                    memcpy(out + (u64)size * k, (void *)(uintptr_t)p, size);
                }
            } break;
            case IR_STORE: {
                VRef P = vref(fr, in->a), X = vref(fr, in->b);
                u64 vs = tsize(I, f->insts[in->b].type);
                bool per_lane = f->insts[in->a].varying || f->insts[in->b].varying;
                if (!per_lane) {
                    if (in->c && !any_on(I, fr, in->c)) break;
                    u64 p;
                    memcpy(&p, P.p, 8);
                    memcpy((void *)(uintptr_t)p, X.p, vs);
                    break;
                }
                for (u32 k = 0; k < I->lanes; k++) {
                    if (!lane_on(fr, in->c, k)) continue;
                    u64 p;
                    memcpy(&p, lane_ptr(P, k), 8);
                    memcpy((void *)(uintptr_t)p, lane_ptr(X, k), vs);
                }
            } break;
            case IR_ATOMIC: {
                // Lane by lane, in lane order: what x86 does, and one of the orders a GPU may pick.
                VRef P = vref(fr, in->a);
                u32 *items = ir_list_items(f, in->list);
                VRef A = vref(fr, items[0]), B = ir_list_count(f, in->list) > 1 ? vref(fr, items[1]) : A;
                bool sg = ty_is_signed(I->t, in->type);
                for (u32 k = 0; k < nl; k++) {
                    if (!lane_on(fr, in->c, k)) continue;
                    u64 p = 0, x = 0, y = 0;
                    memcpy(&p, lane_ptr(P, k), 8);
                    memcpy(&x, lane_ptr(A, k), size);
                    memcpy(&y, lane_ptr(B, k), size);
                    if (!p || (p & (size - 1))) {
                        interp_fail_at(I, f, in->node, "an atomic on a misaligned or null address (lane %u)", k);
                        break;
                    }
                    u64 old = interp_atomic(in->imm, size, sg, (void *)(uintptr_t)p, x, y);
                    memcpy(out + (u64)size * k, &old, size);
                }
            } break;
            case IR_ALLOCA: {
                u64 es = tsize(I, type_get(I->t, in->type)->elem);
                u8 *mem;
                if (in->flags) mem = calloc(nl, es ? es : 1);   // initializers: outlives the call
                else mem = (u8 *)(((uintptr_t)(out + 8 * nl) + 15) & ~(uintptr_t)15);
                for (u32 k = 0; k < nl; k++) {
                    u64 p = (u64)(uintptr_t)(mem + es * k);
                    memcpy(out + 8 * k, &p, 8);
                }
            } break;
            case IR_GLOBAL_ADDR: {
                u64 p = (u64)(uintptr_t)global_address(I, fr, in);
                memcpy(out, &p, 8);
            } break;
            case IR_DATA_ADDR: {
                u64 p = (u64)(uintptr_t)(I->m->data + in->imm);
                memcpy(out, &p, 8);
            } break;
            case IR_SHARED_ADDR: {
                if (!I->kernel || !I->kernel->shared) { interp_fail_at(I, f, in->node, "group_shared memory needs a dispatch"); break; }
                u64 p = (u64)(uintptr_t)(I->kernel->shared + in->imm);
                memcpy(out, &p, 8);
            } break;
            case IR_BOUNDS: {
                for (u32 k = 0; k < I->lanes; k++) {
                    if (!lane_on(fr, in->c, k)) continue;
                    bool neg;
                    u64 idx = rd_index(I, fr, in->a, k, &neg);
                    u64 len;
                    memcpy(&len, lane_ptr(vref(fr, in->b), k), 8);
                    if (neg || idx >= len) {
                        char lane[32] = "";
                        if (f->kind != FK_FN) snprintf(lane, sizeof lane, " (lane %u)", k);
                        if (neg) interp_fail_at(I, f, in->node, "index %lld is negative%s", (long long)idx, lane);
                        else interp_fail_at(I, f, in->node, "index %llu is out of range for length %llu%s",
                                            (unsigned long long)idx, (unsigned long long)len, lane);
                        break;
                    }
                    if (!f->insts[in->a].varying && !f->insts[in->b].varying) break;
                }
            } break;
            case IR_MATH:
                exec_math(I, fr, in, out);
                break;
            case IR_ANY: case IR_ALL: case IR_NONE: case IR_BALLOT: {
                VRef A = vref(fr, in->a);
                u64 bits = 0;
                bool all = true;
                for (u32 k = 0; k < I->lanes; k++) {
                    if (!lane_on(fr, in->c, k)) continue;
                    bool x = *lane_ptr(A, k) != 0;
                    if (x) bits |= 1ull << k;
                    else all = false;
                }
                if (in->op == IR_BALLOT) memcpy(out, &bits, 8);
                else *out = in->op == IR_ANY ? bits != 0 : in->op == IR_ALL ? all : bits == 0;
            } break;
            case IR_REDUCE:
                exec_reduce(I, fr, in, out);
                break;
            case IR_PREFIX_ADD: {
                Sc s = scalar_of(I, elem_of(I, in->type));
                u32 E = count_of(I, in->type);
                VRef A = vref(fr, in->a);
                for (u32 e = 0; e < E; e++) {
                    u8 run_[8];
                    reduce_identity(RED_ADD, s, run_);
                    for (u32 k = 0; k < I->lanes; k++) {
                        memcpy(out + (u64)size * k + e * s.size, run_, s.size);
                        if (lane_on(fr, in->c, k)) reduce_combine(RED_ADD, s, run_, lane_ptr(A, k) + e * s.size);
                    }
                }
            } break;
            case IR_BROADCAST_FIRST: {
                u32 first = 0;
                while (first < I->lanes && !lane_on(fr, in->c, first)) first++;
                if (first == I->lanes) first = 0;
                memcpy(out, lane_ptr(vref(fr, in->a), first), size);
            } break;
            case IR_EXTRACT_LANE: {
                u32 lane = (u32)rd_int(lane_ptr(vref(fr, in->b), 0), scalar_of(I, f->insts[in->b].type)) % I->lanes;
                memcpy(out, lane_ptr(vref(fr, in->a), lane), size);
            } break;
            case IR_SHUFFLE: case IR_ROTATE: {
                VRef A = vref(fr, in->a), B = vref(fr, in->b);
                Sc sb = scalar_of(I, f->insts[in->b].type);
                for (u32 k = 0; k < I->lanes; k++) {
                    u64 x = (u64)rd_int(lane_ptr(B, k), sb);
                    u32 src = in->op == IR_SHUFFLE ? (u32)(x % I->lanes) : (u32)((k + x) % I->lanes);
                    memcpy(out + (u64)size * k, lane_ptr(A, src), size);
                }
            } break;
            case IR_ACTIVE_COUNT: case IR_FIRST_ACTIVE: {
                u32 n = 0, first = I->lanes;
                for (u32 k = 0; k < I->lanes; k++) {
                    if (!lane_on(fr, in->c, k)) continue;
                    if (first == I->lanes) first = k;
                    n++;
                }
                u32 r = in->op == IR_ACTIVE_COUNT ? n : first;
                memcpy(out, &r, 4);
            } break;
            case IR_CALL: {
                u32 *items = ir_list_items(f, in->list);
                u32 n = ir_list_count(f, in->list);
                VRef vals[64];
                for (u32 j = 0; j < n && j < 64; j++) vals[j] = vref(fr, items[j]);
                VRef m = in->c ? vref(fr, in->c) : (VRef){ 0 };
                interp_call(I, in->imm, vals, m, size ? out : NULL);
            } break;
            case IR_CALL_EXTERN:
                exec_extern(I, fr, in, out);
                break;
            case IR_FN_ADDR: {   // a Lane function as a value: its index + 1 (0 is null)
                u64 id = (u64)in->imm + 1;
                memcpy(out, &id, 8);
            } break;
            case IR_EXTERN_ADDR:
            case IR_CALL_PTR:
            case IR_CALL_C:
                exec_fn_value(I, fr, in, out, size);
                break;
            case IR_GPU_SPIRV:
                exec_gpu_spirv(I, fr, in, out);
                break;
            case IR_DISPATCH:
                if (ir_traces(I->m, in->imm)) {
                    Str k = I->m->fns[in->imm]->name;
                    interp_fail_at(I, f, in->node, RAYS_ON_CPU, (int)k.len, k.ptr);
                } else if (I->gpu) gpu_dispatch(I, fr, in);
                else if (I->native) native_dispatch(I, fr, in);
                else exec_dispatch_cpu(I, fr, in);
                break;
            case IR_INTRINSIC:
                if (!exec_texture(I, fr, in, out)) {
                    interp_fail_at(I, f, in->node, "%s is not supported by the interpreter yet", builtin_info[in->imm].name);
                }
                break;
            case IR_EXPECT: {
                VRef A = vref(fr, in->a);
                for (u32 k = 0; k < I->lanes; k++) {
                    if (!lane_on(fr, in->c, k) || *lane_ptr(A, k)) continue;
                    // The source text of the call: from `expect` to its matching ')'.
                    Unit *u = &I->c->modules[f->module]->units[f->unit];
                    Ast *ast = &u->ast;
                    u32 t0 = ast->token[ast->a[in->node]], t = t0, depth = 0;
                    for (; t < u->toks.count; t++) {
                        if (u->toks.kind[t] == TOK_LPAREN) depth++;
                        if (u->toks.kind[t] == TOK_RPAREN && --depth == 0) break;
                    }
                    if (t >= u->toks.count) t = t0;
                    u32 start = u->toks.offset[t0];
                    Str call = { u->text.ptr + start, (i64)(u->toks.offset[t] + u->toks.length[t] - start) };
                    if (f->kind != FK_FN) {
                        interp_fail_at(I, f, ast->a[in->node], "%.*s failed in lane %u", (int)call.len, call.ptr, k);
                    } else {
                        interp_fail_at(I, f, ast->a[in->node], "%.*s failed", (int)call.len, call.ptr);
                    }
                    break;
                }
            } break;
            case IR_JUMP:
                next = in->imm;
                break;
            case IR_BRANCH:
                next = fr->base[fr->lay->offset[in->a]] ? in->imm : in->imm2;
                break;
            case IR_RETURN:
                if (in->a && ret_out) {
                    copy_value(I, ret_out, f->ret_varying && f->kind != FK_FN, vref(fr, in->a), tsize(I, f->ret));
                }
                return;
            case IR_UNREACHABLE:
                interp_fail_at(I, f, in->node, "reached code that should be unreachable");
                return;
            case IR_COUNT:
                break;
            }
        }
        if (next == UINT32_MAX) {
            interp_fail_at(I, f, 0, "block b%u has no terminator", block);
            return;
        }
        enter_block(I, fr, block, next);
        block = next;
    }
}

static void interp_call(Interp *I, u32 fi, const VRef *args, VRef mask, u8 *ret_out) {
    IrFunc *f = I->m->fns[fi];
    if (!f->built && I->comptime) ensure_lowered(I->c, I->m, fi);
    if (!f->built || f->broken) {
        I->callee_errors = true;
        interp_fail_at(I, f, 0, "'%.*s' cannot run: it has errors, or it is still being checked",
                       (int)f->name.len, f->name.ptr);
        return;
    }
    if (f->kind != FK_FN) I->used_spmd = true;
    if (++I->depth > 1000) {
        interp_fail_at(I, f, 0, "calls nested more than 1000 deep");
        I->depth--;
        return;
    }
    FnLayout *lay = layout_of(I, fi);
    u64 saved = I->stack_top;
    if (I->stack_top + lay->frame_size > I->stack_size) {
        interp_fail_at(I, f, 0, "interpreter stack overflow");
        I->depth--;
        return;
    }
    Frame fr = { f, lay, I->stack + I->stack_top };
    I->stack_top += lay->frame_size;
    memset(fr.base, 0, lay->frame_size);
    run(I, &fr, args, mask, ret_out);
    I->stack_top = saved;
    I->depth--;
}

static void interp_init(Interp *I, Checker *c, IrModule *m, u32 lanes, bool comptime) {
    memset(I, 0, sizeof *I);
    I->c = c;
    I->m = m;
    I->t = &c->types;
    I->lanes = lanes;
    I->comptime = comptime;
    I->fuel = 10000000;
    I->stack_size = comptime ? 4ull << 20 : 64ull << 20;
    I->stack = VirtualAlloc(NULL, I->stack_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

// Global memory is kept when `keep_globals` is set: compile-time values may
// point into it.
static void interp_free(Interp *I, bool keep_globals) {
    VirtualFree(I->stack, 0, MEM_RELEASE);
    if (!keep_globals) {
        for (u32 g = 0; g < I->global_cap; g++) {
            if (I->global_mem[g] && I->global_mem[g] != I->c->syms[I->m->globals[g].sym]->const_bytes) free(I->global_mem[g]);
        }
    }
}

// Runs a function with no arguments (a test, or a compile-time expression),
// writing its result to `ret_out`. Returns false with I->message on failure.
static bool interp_run(Interp *I, u32 fi, u8 *ret_out) {
    I->failed = false;
    I->message[0] = 0;
    I->stack_top = 0;
    I->depth = 0;
    VRef none = { 0 };
    __try {
        interp_call(I, fi, NULL, none, ret_out);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        interp_fail_at(I, I->m->fns[fi], 0, "invalid memory access");
    }
    return !I->failed;
}
