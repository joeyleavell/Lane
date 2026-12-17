// gpu_run.c: running dispatches on the GPU under `lane test --gpu`.
//
// Every cpu.dispatch in a test runs twice: in the interpreter, at the GPU's
// lane count, and then on the GPU (through runtime/gpu) from the same
// starting memory. Every buffer the arguments reach must come out the same,
// bit for bit; the first difference fails the test. In this mode std.mem
// arenas allocate from the GPU heap, so slices have device addresses.

typedef struct GpuKernelEntry {
    u32            fi, lanes;
    LaneGpuKernel *kernel;
    SpvResult      spv;
    bool           approximate;   // uses sqrt or a transcendental function
} GpuKernelEntry;

typedef struct GpuRunner {
    LaneGpu        *gpu;
    GpuKernelEntry  entries[256];
    u32             entry_count;
    u32             dispatches, compared, approximate, gpu_only;
} GpuRunner;

typedef struct GpuBuffer {
    u8    *host;
    u64    size;
    Str    param;          // the argument it came from, for messages
    TypeId elem;           // element type, for messages
    u8    *before, *cpu;   // snapshots
} GpuBuffer;

typedef struct GpuArgs {
    u8        push[256];
    GpuBuffer buffers[64];
    u32       count;
    char      error[256];
} GpuArgs;

// Copies an argument into the push constants, turning every slice and
// pointer it holds into a device address and recording the memory it reaches.
static bool gpu_translate(Interp *I, GpuRunner *R, TypeId type, u8 *p, Str param, GpuArgs *a) {
    Types *t = I->t;
    const Type ty = *type_get(t, type);
    switch ((TypeKind)ty.kind) {
    case TY_SLICE: case TY_PTR: {
        u64 host;
        memcpy(&host, p, 8);
        u64 size = ty.kind == TY_SLICE ? 0 : tsize(I, ty.elem);
        if (ty.kind == TY_SLICE) {
            u64 n;
            memcpy(&n, p + 8, 8);
            size = n * tsize(I, ty.elem);
        }
        if (!host || !size) return true;
        u64 device;
        if (!lane_gpu_address(R->gpu, (void *)(uintptr_t)host, &device) ||
            !lane_gpu_address(R->gpu, (u8 *)(uintptr_t)host + size, &device)) {
            snprintf(a->error, sizeof a->error, "argument '%.*s' points to memory the GPU cannot see; allocate GPU "
                     "buffers from an arena (mem.alloc)", (int)param.len, param.ptr);
            return false;
        }
        lane_gpu_address(R->gpu, (void *)(uintptr_t)host, &device);
        memcpy(p, &device, 8);
        if (a->count < ARRAY_COUNT(a->buffers)) {
            a->buffers[a->count++] = (GpuBuffer){ (u8 *)(uintptr_t)host, size, param, ty.elem, NULL, NULL };
        }
        return true;
    }
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = I->c->syms[ty.decl];
        type_size(I->c, type);
        for (u32 i = 0; i < s->field_count; i++) {
            if (!gpu_translate(I, R, s->fields[i].type, p + s->fields[i].offset, param, a)) return false;
        }
        return true;
    }
    case TY_ARRAY:
        for (u64 i = 0; i < ty.count; i++) {
            if (!gpu_translate(I, R, ty.elem, p + tsize(I, ty.elem) * i, param, a)) return false;
        }
        return true;
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(t, type); i++) {
            if (!gpu_translate(I, R, type_tuple_elem(t, type, i), p + tuple_offset(I->c, type, i), param, a)) return false;
        }
        return true;
    default:
        return true;
    }
}

// Does a kernel (or anything it calls) use an operation whose GPU precision
// Vulkan only bounds: float division, sqrt, and the transcendental functions?
static bool uses_approximate_math(Types *t, IrModule *m, u32 fi, u8 *seen) {
    if (seen[fi]) return false;
    seen[fi] = 1;
    IrFunc *f = m->fns[fi];
    for (IrValue v = 1; v < f->inst_count; v++) {
        IrInst *in = &f->insts[v];
        if (in->op == IR_MATH) {
            switch (in->imm) {
            case MATH_SQRT: case MATH_SIN: case MATH_COS: case MATH_EXP: case MATH_LOG: case MATH_POW:
            case MATH_LENGTH: case MATH_NORMALIZE: return true;
            }
        }
        if (in->op == IR_DIV || in->op == IR_REM) {
            TypeKind k = type_kind(t, in->type);
            TypeId s = (k == TY_VECTOR || k == TY_MATRIX) ? type_get(t, in->type)->elem : in->type;
            if (type_kind(t, s) == TY_FLOAT) return true;   // within 2.5 ULP on the GPU
        }
        if (in->op == IR_CALL && uses_approximate_math(t, m, in->imm, seen)) return true;
    }
    return false;
}

static GpuKernelEntry *gpu_kernel_for(Interp *I, GpuRunner *R, u32 fi, char *err, size_t err_size) {
    for (u32 i = 0; i < R->entry_count; i++) {
        if (R->entries[i].fi == fi && R->entries[i].lanes == I->lanes) return &R->entries[i];
    }
    if (R->entry_count == ARRAY_COUNT(R->entries)) { snprintf(err, err_size, "too many kernels"); return NULL; }
    GpuKernelEntry *e = &R->entries[R->entry_count];
    e->fi = fi;
    e->lanes = I->lanes;
    u32 errors = I->c->diags->error_count;
    if (!spirv_kernel(I->c, I->m, fi, I->lanes, &e->spv)) {
        snprintf(err, err_size, "the kernel cannot be compiled for the GPU");
        if (I->c->diags->count) diags_print(I->c->diags, false);   // says which feature
        I->c->diags->count = 0;
        I->c->diags->error_count = errors;
        return NULL;
    }
    IrFunc *k = I->m->fns[fi];
    char entry[256];
    snprintf(entry, sizeof entry, "%.*s", (int)k->name.len, k->name.ptr);
    e->kernel = lane_gpu_kernel(R->gpu, e->spv.words, e->spv.count, entry, e->spv.push_size, I->lanes, err, err_size);
    if (!e->kernel) return NULL;
    u8 *seen = calloc(I->m->fn_count + 1, 1);
    e->approximate = uses_approximate_math(I->t, I->m, fi, seen);
    free(seen);
    R->entry_count++;
    return e;
}

// A scalar element as text, for a mismatch message.
static void gpu_value_text(Interp *I, TypeId type, const u8 *p, char *buf, size_t size) {
    TypeKind k = type_kind(I->t, type);
    if (k == TY_VECTOR || k == TY_MATRIX) {
        TypeId e = type_get(I->t, type)->elem;
        u64 es = tsize(I, e);
        u32 n = count_of(I, type);
        size_t at = 0;
        at += (size_t)snprintf(buf + at, size - at, "(");
        for (u32 i = 0; i < n && at < size; i++) {
            char one[64];
            gpu_value_text(I, e, p + es * i, one, sizeof one);
            at += (size_t)snprintf(buf + at, size - at, "%s%s", i ? ", " : "", one);
        }
        if (at < size) snprintf(buf + at, size - at, ")");
        return;
    }
    Sc s = scalar_of(I, type);
    if (s.k == SC_FLOAT) { snprintf(buf, size, "%.9g", rd_float(p, s)); return; }
    if (s.k == SC_BOOL) { snprintf(buf, size, "%s", *p ? "true" : "false"); return; }
    if (s.k == SC_INT) { snprintf(buf, size, s.sg ? "%lld" : "%llu", (long long)rd_int(p, s)); return; }
    size_t at = 0;
    u64 n = tsize(I, type);
    for (u64 i = 0; i < n && at + 3 < size; i++) at += (size_t)snprintf(buf + at, size - at, "%02x", p[i]);
}

// Compares one value field by field (so padding does not count). Floats in
// an approximate kernel may differ by 1e-3 relative (absolute below 1).
static bool gpu_same(Interp *I, TypeId type, const u8 *g, const u8 *c, bool approximate) {
    const Type ty = *type_get(I->t, type);
    switch ((TypeKind)ty.kind) {
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = I->c->syms[ty.decl];
        type_size(I->c, type);
        for (u32 i = 0; i < s->field_count; i++) {
            u64 o = s->fields[i].offset;
            if (!gpu_same(I, s->fields[i].type, g + o, c + o, approximate)) return false;
        }
        return true;
    }
    case TY_TUPLE:
        for (u32 i = 0; i < type_tuple_count(I->t, type); i++) {
            u64 o = tuple_offset(I->c, type, i);
            if (!gpu_same(I, type_tuple_elem(I->t, type, i), g + o, c + o, approximate)) return false;
        }
        return true;
    case TY_ARRAY: case TY_VECTOR: case TY_MATRIX: {
        TypeId e = ty.kind == TY_MATRIX ? ty.elem : ty.elem;
        u64 n = ty.kind == TY_MATRIX ? ty.count * ty.bits : ty.count;
        u64 es = tsize(I, e);
        for (u64 i = 0; i < n; i++) if (!gpu_same(I, e, g + es * i, c + es * i, approximate)) return false;
        return true;
    }
    case TY_FLOAT: {
        u64 size = tsize(I, type);
        if (!memcmp(g, c, size)) return true;
        Sc s = scalar_of(I, type);
        double a = rd_float(g, s), b = rd_float(c, s);
        if (a != a && b != b) return true;   // the bits of a NaN are unspecified
        if (!approximate) return false;
        double scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
        return fabs(a - b) <= 1e-3 * (scale > 1.0 ? scale : 1.0);
    }
    default:
        return !memcmp(g, c, tsize(I, type));
    }
}

static void gpu_mismatch(Interp *I, Frame *fr, IrInst *in, IrFunc *k, GpuBuffer *b, bool approximate) {
    u64 es = tsize(I, b->elem);
    u64 first = 0;
    if (es) {
        u64 n = b->size / es;
        while (first < n && gpu_same(I, b->elem, b->host + first * es, b->cpu + first * es, approximate)) first++;
        first *= es;
        while (first < b->size && b->host[first] == b->cpu[first] && type_kind(I->t, b->elem) != TY_STRUCT) first++;
    }
    u64 index = es ? first / es : 0;
    char gv[256], cv[256];
    gpu_value_text(I, b->elem, b->host + index * es, gv, sizeof gv);
    gpu_value_text(I, b->elem, b->cpu + index * es, cv, sizeof cv);
    char where[128];
    if (type_kind(I->t, b->elem) == TY_STRUCT || type_kind(I->t, b->elem) == TY_PACKED) {
        snprintf(where, sizeof where, "%.*s[%llu], byte %llu", (int)b->param.len, b->param.ptr,
                 (unsigned long long)index, (unsigned long long)(first - index * es));
    } else {
        snprintf(where, sizeof where, "%.*s[%llu]", (int)b->param.len, b->param.ptr, (unsigned long long)index);
    }
    interp_fail_at(I, fr->f, in->node, "GPU and interpreter disagree on kernel '%.*s' at lane_count %u: %s is %s on "
                   "the GPU, %s in the interpreter", (int)k->name.len, k->name.ptr, I->lanes, where, gv, cv);
}

static void *gpu_heap_alloc(Interp *I, u64 size, u64 align) {
    return lane_gpu_alloc(I->gpu->gpu, size, align);
}

static void gpu_dispatch(Interp *I, Frame *fr, IrInst *in) {
    GpuRunner *R = I->gpu;
    IrFunc *k = I->m->fns[in->imm];
    char err[512] = "";
    GpuKernelEntry *e = gpu_kernel_for(I, R, in->imm, err, sizeof err);
    if (!e) { interp_fail_at(I, fr->f, in->node, "GPU: %s", err); return; }

    u32 *args = ir_list_items(fr->f, in->list);
    u32 n = ir_list_count(fr->f, in->list);
    u32 count = (u32)rd_int(lane_ptr(vref(fr, args[0]), 0), scalar_of(I, fr->f->insts[args[0]].type));
    GpuArgs *a = calloc(1, sizeof *a);
    for (u32 i = 0; i + 1 < n && i < e->spv.param_count; i++) {
        SpvParam *p = &e->spv.params[i];
        memcpy(a->push + p->offset, lane_ptr(vref(fr, args[i + 1]), 0), p->size);
        if (!gpu_translate(I, R, p->type, a->push + p->offset, p->name, a)) {
            interp_fail_at(I, fr->f, in->node, "GPU: %s", a->error);
            free(a);
            return;
        }
    }

    // The interpreter first, from a snapshot of every buffer.
    for (u32 i = 0; i < a->count; i++) {
        a->buffers[i].before = malloc(a->buffers[i].size);
        memcpy(a->buffers[i].before, a->buffers[i].host, a->buffers[i].size);
    }
    bool compare = true;
    exec_dispatch_cpu(I, fr, in);
    if (I->failed && I->barrier_unsupported) {
        // The interpreter cannot run this kernel yet: check the GPU alone.
        I->failed = false;
        I->message[0] = 0;
        I->barrier_unsupported = false;
        compare = false;
    }
    if (!I->failed) {
        for (u32 i = 0; i < a->count; i++) {
            a->buffers[i].cpu = malloc(a->buffers[i].size);
            memcpy(a->buffers[i].cpu, a->buffers[i].host, a->buffers[i].size);
            memcpy(a->buffers[i].host, a->buffers[i].before, a->buffers[i].size);
        }
        // Then the GPU, from the same memory.
        u32 groups = (count + k->group[0] - 1) / k->group[0];
        R->dispatches++;
        if (!lane_gpu_dispatch(R->gpu, e->kernel, a->push, e->spv.push_size, groups ? groups : 1, 1, 1, err, sizeof err)) {
            interp_fail_at(I, fr->f, in->node, "GPU: %s", err);
        } else if (compare) {
            if (e->approximate) R->approximate++;
            else R->compared++;
            for (u32 i = 0; i < a->count; i++) {
                GpuBuffer *b = &a->buffers[i];
                u64 es = tsize(I, b->elem);
                bool same = true;
                for (u64 o = 0; es && o + es <= b->size && same; o += es) {
                    same = gpu_same(I, b->elem, b->host + o, b->cpu + o, e->approximate);
                }
                if (!same) {
                    gpu_mismatch(I, fr, in, k, b, e->approximate);
                    break;
                }
            }
        } else {
            R->gpu_only++;
        }
    }
    for (u32 i = 0; i < a->count; i++) {
        free(a->buffers[i].before);
        free(a->buffers[i].cpu);
    }
    free(a);
}
