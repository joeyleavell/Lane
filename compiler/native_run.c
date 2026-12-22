// native_run.c: running dispatches as native code under `lane test --native`.
//
// Like --gpu: every cpu.dispatch in a test runs in the interpreter (at
// lane_count 8) and as native AVX2 code from the same memory, and every
// buffer and texture must come out the same, bit for bit.

typedef struct NativeEntry {
    u32          fi;
    NativeKernel kernel;
} NativeEntry;

typedef struct NativeRunner {
    NativeEntry entries[256];
    u32         entry_count;
    NGen       *layout;   // leaf layouts for argument conversion
    u32         dispatches, compared;
    u64         interp_ns, native_ns;   // time in the interpreter and in native code
} NativeRunner;

static bool llvm_selected(void);
static bool llvm_jit_kernel(Checker *c, IrModule *m, u32 fi, NativeKernel *out);

static NativeKernel *native_kernel_for(Interp *I, NativeRunner *R, u32 fi) {
    for (u32 i = 0; i < R->entry_count; i++) if (R->entries[i].fi == fi) return &R->entries[i].kernel;
    if (R->entry_count == ARRAY_COUNT(R->entries)) return NULL;
    NativeEntry *e = &R->entries[R->entry_count];
    u32 errors = I->c->diags->error_count;
    // lane test --native --release: through LLVM, as release builds compile kernels.
    if (!(llvm_selected() ? llvm_jit_kernel(I->c, I->m, fi, &e->kernel) : native_compile(I->c, I->m, fi, &e->kernel))) {
        if (I->c->diags->count) diags_print(I->c->diags, false);   // says which operation
        I->c->diags->count = 0;
        I->c->diags->error_count = errors;
        return NULL;
    }
    e->fi = fi;
    R->entry_count++;
    return &e->kernel;
}

// How many of the size bytes at p can be read, from the first on.
static u64 native_readable(const u8 *p, u64 size) {
    u64 n = 0;
    while (n < size) {
        MEMORY_BASIC_INFORMATION mi;
        if (!VirtualQuery(p + n, &mi, sizeof mi) || mi.State != MEM_COMMIT || (mi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) break;
        n = (u64)((const u8 *)mi.BaseAddress + mi.RegionSize - p);
    }
    return n < size ? n : size;
}

// Records the buffers an argument reaches (no address translation: native
// code uses host memory directly).
static void native_collect(Interp *I, TypeId type, u8 *p, Str param, GpuArgs *a) {
    const Type ty = *type_get(I->t, type);
    switch ((TypeKind)ty.kind) {
    case TY_SLICE: case TY_PTR: {
        u64 host, size;
        memcpy(&host, p, 8);
        if (ty.kind == TY_SLICE) { u64 n; memcpy(&n, p + 8, 8); size = n * tsize(I, ty.elem); }
        else size = tsize(I, ty.elem);
        if (host && size && a->count < ARRAY_COUNT(a->buffers)) {
            u64 readable = native_readable((u8 *)(uintptr_t)host, size);
            if (readable < size) {
                char tn[128];
                if (!a->error[0]) snprintf(a->error, sizeof a->error, "argument '%.*s' (%s) points to %llu bytes, but only %llu can be "
                                           "read there (lane test --native copies all of what an argument points to)",
                                           (int)param.len, param.ptr, TN(I->c, type, tn), (unsigned long long)size, (unsigned long long)readable);
                return;
            }
            a->buffers[a->count++] = (GpuBuffer){ (u8 *)(uintptr_t)host, size, param, ty.elem, NULL, NULL };
        }
        return;
    }
    case TY_STRUCT: case TY_RESOURCES: {
        Symbol *s = I->c->syms[ty.decl];
        type_size(I->c, type);
        for (u32 i = 0; i < s->field_count; i++) native_collect(I, s->fields[i].type, p + s->fields[i].offset, param, a);
        return;
    }
    case TY_ARRAY:
        for (u64 i = 0; i < ty.count; i++) native_collect(I, ty.elem, p + tsize(I, ty.elem) * i, param, a);
        return;
    default:
        return;
    }
}

// Per-gang state of a native dispatch: each gang has a context of its own
// (its ids; failures), so gangs can run side by side on fibers.
typedef struct NativeGangs {
    NativeKernel *nk;
    u8           *args;
    NativeCtx     ctx[64];
    u32           masks[64][NL];
    u32           csr;
    u32           crash;   // an exception code, or 0
} NativeGangs;

static void native_gang_body(void *p, u32 g) {
    NativeGangs *G = p;
    _mm_setcsr(G->csr | 0x8040);   // FTZ and DAZ, as the interpreter computes f32 (per fiber)
    __try {
        G->nk->fn(G->args, NULL, &G->ctx[g], (u8 *)G->masks[g]);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_ILLEGAL_INSTRUCTION
                || GetExceptionCode() == EXCEPTION_STACK_OVERFLOW ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        G->crash = GetExceptionCode();
        G->ctx[g].failed = 4;
    }
    _mm_setcsr(G->csr);
}

static void native_gang_nop(void *p, u32 g) { (void)p; (void)g; }

// Runs a kernel natively over the grid like exec_dispatch_cpu: the gangs of
// a workgroup one after another, or on fibers when the kernel has barriers.
// Returns false (with I->message) on failure.
static bool native_run_grid(Interp *I, Frame *fr, IrInst *in, NativeKernel *nk, IrFunc *k, u8 *args, const u32 count[3]) {
    u32 group_size[3], group_count[3];
    for (u32 d = 0; d < 3; d++) {
        group_size[d] = k->group[d] ? k->group[d] : 1;
        group_count[d] = (count[d] + group_size[d] - 1) / group_size[d];
    }
    u32 group_lanes = group_size[0] * group_size[1] * group_size[2];
    u32 gangs = (group_lanes + NL - 1) / NL;
    bool fibers = gangs > 1 && kernel_uses_barrier(k);
    if (gangs > 64 && fibers) { interp_fail_at(I, fr->f, in->node, "native: a workgroup of more than 64 gangs with group_barrier"); return false; }
    NativeGangs *G = calloc(1, sizeof *G);
    G->nk = nk;
    G->args = args;
    G->csr = _mm_getcsr();
    u8 *shared = k->shared_size ? calloc(1, k->shared_size) : NULL;
    g_native_interp = I;
    // Each gang's local ids and mask, as the runtime has them: without
    // barriers one call runs a workgroup's gangs (the kernel's gang loop).
    u32 (*gang_local)[3][NL] = calloc(gangs, sizeof *gang_local);
    u32 (*gang_mask)[NL] = calloc(gangs, sizeof *gang_mask);
    for (u32 g = 0; g < gangs; g++) {
        for (u32 l = 0; l < NL; l++) {
            u32 linear = g * NL + l;
            gang_local[g][0][l] = linear % group_size[0];
            gang_local[g][1][l] = (linear / group_size[0]) % group_size[1];
            gang_local[g][2][l] = linear / (group_size[0] * group_size[1]);
            gang_mask[g][l] = linear < group_lanes ? 0xFFFFFFFFu : 0;
        }
    }
    u32 total = group_count[0] * group_count[1] * group_count[2];
    NativeCtx *failed = NULL;
    // As the runtime: one call for every workgroup when the kernel can go on
    // from one to the next itself (1-D workgroups of whole gangs, a 1-D grid,
    // no barriers or shared memory).
    bool chain = !fibers && !shared && group_size[1] == 1 && group_size[2] == 1 && group_size[0] % NL == 0 &&
                 group_count[1] == 1 && group_count[2] == 1;
    for (u32 gi = 0; gi < total && !failed; gi = chain ? total : gi + 1) {
        u32 group_id[3] = { gi % group_count[0], (gi / group_count[0]) % group_count[1], gi / (group_count[0] * group_count[1]) };
        if (shared) memset(shared, 0, k->shared_size);
        for (u32 g = 0; g < (fibers ? gangs : 1u) && !failed; g++) {
            u32 slot = fibers ? g : 0;
            NativeCtx *ctx = &G->ctx[slot];
            memset(ctx, 0, sizeof *ctx);
            ctx->shared = shared;
            ctx->csr_ftz = G->csr | 0x8040;
            ctx->csr_default = G->csr & ~0x8040u;
            ctx->subgroup = g;
            ctx->gang_end = fibers ? 0 : gangs;   // without barriers: the kernel goes on to the next gangs
            ctx->group_end = chain ? total : 0;
            ctx->gang_local = &gang_local[0][0][0];
            ctx->gang_mask = &gang_mask[0][0];
            for (u32 d = 0; d < 3; d++) {
                ctx->group_id[d] = group_id[d];
                ctx->group_count[d] = group_count[d];
                ctx->group_base[d] = group_id[d] * group_size[d];
            }
            for (u32 l = 0; l < NL; l++) {
                u32 linear = g * NL + l;
                u32 local[3] = { linear % group_size[0], (linear / group_size[0]) % group_size[1],
                                 linear / (group_size[0] * group_size[1]) };
                for (u32 d = 0; d < 3; d++) {
                    ctx->local_id[d][l] = local[d];
                    ctx->global_id[d][l] = group_id[d] * group_size[d] + local[d];
                }
                G->masks[slot][l] = linear < group_lanes ? 0xFFFFFFFFu : 0;
            }
            if (!fibers) {
                native_gang_body(G, 0);
                if (ctx->failed) failed = ctx;
            }
        }
        if (fibers) {
            run_gangs(gangs, native_gang_body, native_gang_nop, native_gang_nop, G);
            for (u32 g = 0; g < gangs && !failed; g++) if (G->ctx[g].failed) failed = &G->ctx[g];
        }
    }
    free(shared);
    free(gang_local);
    free(gang_mask);
    bool ok = !failed;
    if (failed) {
        IrFunc *where = I->m->fns[failed->fail_fn];
        if (failed->failed == 4) {
            interp_fail_at(I, fr->f, in->node, "native code crashed (exception 0x%08lx)", (unsigned long)G->crash);
        } else if (failed->failed == 1) {
            interp_fail_at(I, where, failed->fail_node, "native: index %llu is out of range for length %llu (lane %u)",
                           (unsigned long long)failed->fail_a, (unsigned long long)failed->fail_b, failed->fail_lane);
        } else if (failed->failed == 3) {
            interp_fail_at(I, where, failed->fail_node, "native: expect failed in lane %u", failed->fail_lane);
        } else {
            interp_fail_at(I, where, failed->fail_node, "native: reached code that should be unreachable");
        }
    }
    free(G);
    return ok;
}

static void native_dispatch(Interp *I, Frame *fr, IrInst *in) {
    NativeRunner *R = I->native;
    IrFunc *k = I->m->fns[in->imm];
    NativeKernel *nk = native_kernel_for(I, R, in->imm);
    if (!nk) { interp_fail_at(I, fr->f, in->node, "%s: kernel '%.*s' cannot be compiled yet", llvm_selected() ? "LLVM" : "x86", (int)k->name.len, k->name.ptr); return; }

    u32 *args = ir_list_items(fr->f, in->list);
    u32 n = ir_list_count(fr->f, in->list);
    u32 count[3] = { 1, 1, 1 };
    u32 count_dims = count_of(I, fr->f->insts[args[0]].type);
    for (u32 d = 0; d < count_dims && d < 3; d++) memcpy(&count[d], lane_ptr(vref(fr, args[0]), 0) + 4 * d, 4);

    // Arguments in the kernel's slot layout; the buffers they reach.
    u64 large = 0;   // (large ones by address: copies after the block)
    for (u32 i = 0; i + 1 < n && i < k->param_count; i++) large += (type_size(I->c, k->param_types[i]) + 31) & ~31ull;
    u8 *block = calloc(1, nk->args_size + 32 + large), *copy = block + ((nk->args_size + 31) & ~31u);
    GpuArgs *a = calloc(1, sizeof *a);
    Symbol *ks = I->c->syms[k->sym];
    for (u32 i = 0; i + 1 < n && i < k->param_count; i++) {
        u8 *value = lane_ptr(vref(fr, args[i + 1]), 0);
        if (nk->mem_args) memcpy(block + nk->param_off[i], value, type_size(I->c, k->param_types[i]));
        else if (!k->param_varying[i] && ng_big(R->layout, k->param_types[i])) {
            u64 size = type_size(I->c, k->param_types[i]);
            memcpy(copy, value, size);
            memcpy(block + nk->param_off[i], &copy, 8);
            copy += (size + 31) & ~31ull;
        } else native_value_from_mem(R->layout, k->param_types[i], value, block + nk->param_off[i]);
        native_collect(I, k->param_types[i], value, ks->sig.params[i].name, a);
    }
    if (a->error[0]) interp_fail_at(I, fr->f, in->node, "%s", a->error);

    // Module variables: created (and initialized) by the interpreter, compared like buffers.
    for (u32 i = 0; i < nk->global_count && !I->failed; i++) {
        u32 g = nk->globals[i];
        IrInst probe = { .op = IR_GLOBAL_ADDR, .imm = g, .node = in->node };
        u8 *p = global_address(I, fr, &probe);
        nk->global_table[g] = p;
        IrGlobal *gl = &I->m->globals[g];
        if (p && a->count < ARRAY_COUNT(a->buffers)) {
            a->buffers[a->count++] = (GpuBuffer){ p, tsize(I, gl->type), I->c->syms[gl->sym]->name, gl->type, NULL, NULL };
        }
    }
    if (I->failed) { free(a); free(block); return; }

    // The interpreter first, from a snapshot; then native code from the same memory.
    for (u32 i = 0; i < a->count; i++) {
        a->buffers[i].before = malloc(a->buffers[i].size);
        memcpy(a->buffers[i].before, a->buffers[i].host, a->buffers[i].size);
    }
    u32 ntex = g_texture_count;
    u8 **tex_before = calloc(ntex + 1, sizeof(u8 *)), **tex_cpu = calloc(ntex + 1, sizeof(u8 *));
    for (u32 i = 0; i < ntex; i++) {
        tex_before[i] = malloc(texture_bytes(&g_textures[i]));
        memcpy(tex_before[i], g_textures[i].data, texture_bytes(&g_textures[i]));
    }
    u64 t0 = time_now_ns();
    exec_dispatch_cpu(I, fr, in);
    R->interp_ns += time_now_ns() - t0;
    if (!I->failed) {
        for (u32 i = 0; i < a->count; i++) {
            a->buffers[i].cpu = malloc(a->buffers[i].size);
            memcpy(a->buffers[i].cpu, a->buffers[i].host, a->buffers[i].size);
            memcpy(a->buffers[i].host, a->buffers[i].before, a->buffers[i].size);
        }
        for (u32 i = 0; i < ntex; i++) {
            tex_cpu[i] = malloc(texture_bytes(&g_textures[i]));
            memcpy(tex_cpu[i], g_textures[i].data, texture_bytes(&g_textures[i]));
            memcpy(g_textures[i].data, tex_before[i], texture_bytes(&g_textures[i]));
        }
        R->dispatches++;
        u64 t1 = time_now_ns();
        bool ran = native_run_grid(I, fr, in, nk, k, block, count);
        R->native_ns += time_now_ns() - t1;
        if (ran) {
            R->compared++;
            for (u32 i = 0; i < a->count && !I->failed; i++) {
                GpuBuffer *b = &a->buffers[i];
                u64 es = tsize(I, b->elem);
                for (u64 o = 0; es && o + es <= b->size; o += es) {
                    if (!gpu_same(I, b->elem, b->host + o, b->cpu + o, false)) {
                        char gv[256], cv[256];
                        gpu_value_text(I, b->elem, b->host + o, gv, sizeof gv);
                        gpu_value_text(I, b->elem, b->cpu + o, cv, sizeof cv);
                        interp_fail_at(I, fr->f, in->node, "native code and the interpreter disagree on kernel '%.*s': "
                                       "%.*s[%llu] is %s natively, %s in the interpreter", (int)k->name.len, k->name.ptr,
                                       (int)b->param.len, b->param.ptr, (unsigned long long)(o / es), gv, cv);
                        break;
                    }
                }
            }
            for (u32 i = 0; i < ntex && !I->failed; i++) {
                LaneTexture *t = &g_textures[i];
                if (memcmp(t->data, tex_cpu[i], texture_bytes(t)) != 0) {
                    interp_fail_at(I, fr->f, in->node, "native code and the interpreter disagree on kernel '%.*s': texture %u",
                                   (int)k->name.len, k->name.ptr, i);
                }
            }
        }
    }
    for (u32 i = 0; i < a->count; i++) { free(a->buffers[i].before); free(a->buffers[i].cpu); }
    for (u32 i = 0; i < ntex; i++) { free(tex_before[i]); free(tex_cpu[i]); }
    free(tex_before);
    free(tex_cpu);
    free(a);
    free(block);
}

static NativeRunner *native_runner_create(Checker *c) {
    NativeRunner *R = calloc(1, sizeof *R);
    R->layout = arena_item(c->arena, NGen);
    R->layout->c = c;
    R->layout->t = &c->types;
    R->layout->arena = c->arena;
    return R;
}
