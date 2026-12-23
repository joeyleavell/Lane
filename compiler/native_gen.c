// native_gen.c: functions and modules to x86-64: each function through the
// code generator in native2.c, unwind data, debug variables, and the JIT
// (native.c has the shared state, the slot layout and the C helpers).

static void npar_claim(struct NParQueue *P, u32 fi);

// Called by code that is not this backend's (the C runtime, C through a callback, a program LLVM
// compiled), which keeps xmm6-15 over calls: a kernel, the program's entry, an export, a function
// used as a value. Lane functions calling each other directly keep no ymm register.
static bool ng_is_entry(NGen *G, u32 fi) {
    IrFunc *f = G->m->fns[fi];
    return f->kind == FK_KERNEL || fi == G->entry_fi || f->outside;
}

static u32 native_fn_label(NGen *G, u32 fi) {
    if (G->worker) {   // a label of the worker's own; the function is queued for some worker to compile
        for (u32 k = 0; k < G->wl_count; k++) if (G->wl[k].fi == fi) return G->wl[k].label;
        if (G->wl_count == G->wl_cap) {
            u32 cap = G->wl_cap ? G->wl_cap * 2 : 32;
            struct NWorkerLabel *w = arena_array(G->arena, struct NWorkerLabel, cap);
            if (G->wl_count) memcpy(w, G->wl, sizeof *w * G->wl_count);
            G->wl = w;
            G->wl_cap = cap;
        }
        u32 label = x_label(&G->x);
        G->wl[G->wl_count++] = (struct NWorkerLabel){ fi, label };
        npar_claim(G->par, fi);
        return label;
    }
    if (!G->fn_labels[fi]) {
        G->fn_labels[fi] = x_label(&G->x) + 1;
        ng_push_u32(G, &G->queue, &G->queue_count, &G->queue_cap, fi);
    }
    return G->fn_labels[fi] - 1;
}

// Layout of a callee's argument block: its parameters' slots, then its mask.
static u32 param_block_offset(NGen *G, IrFunc *g, u32 index) {
    u32 off = 0;
    for (u32 i = 0; i < index; i++) off += arg_size(G, g->param_types[i], g->kind != FK_FN && g->param_varying[i]);
    return off;
}

static u32 gang_prefix(IrFunc *f);
static bool nx_function(NGen *G, u32 fi);
static u32 native_fn_label(NGen *G, u32 fi);

static const int ng_gprs[] = { RBX, RSI, RDI, R12, R13, R14, R15 };   // callee-saved, as the save area holds them

// A kernel's gang loop re-enters its first block after this many
// instructions: the entry mask, constants and parameters, which are the same
// for every gang (the latch reloads the mask). 0: not a kernel.
static u32 gang_prefix(IrFunc *f) {
    if (f->kind != FK_KERNEL || !f->block_count) return 0;
    IrBlock *bl = &f->blocks[0];
    u32 i = bl->phi_count;
    while (i < bl->count) {
        u8 op = f->insts[bl->insts[i]].op;
        if (op != IR_ENTRY_MASK && op != IR_PARAM && op != IR_CONST) break;
        i++;
    }
    return i;
}

// Windows x64 unwind data (UNWIND_INFO) for every generated function into
// `out` (4-byte aligned; NULL: only the size). unwind_at[i] receives the
// offset of function i's info. The prologue is push rbp; mov rbp, rsp; sub
// rsp, frame; then the callee-saved registers are stored at fixed offsets
// from rsp, which does not move in the body: so no frame register is
// described, and the saves count as part of the prologue.
static u32 ng_unwind(NGen *G, u8 *out, u32 *unwind_at) {
    u32 n = 0;
    for (u32 i = 0; i < G->func_count; i++) {
        NFunc *f = &G->funcs[i];
        u16 codes[64];
        u32 nc = 0;
        u8 end = (u8)(f->prolog_end - f->start);
        #define UW(off, op, info) ((u16)((off) | ((op) | (info) << 4) << 8))
        for (int r = 15; r >= 6; r--) {
            if (!(f->xmms >> r & 1)) continue;
            codes[nc++] = UW(end, 8, r);   // UWOP_SAVE_XMM128, offset / 16
            codes[nc++] = (u16)((f->save_area + 64 + 16 * (r - 6)) / 16);
        }
        for (int i2 = ARRAY_COUNT(ng_gprs) - 1; i2 >= 0; i2--) {
            if (!(f->gprs >> ng_gprs[i2] & 1)) continue;
            codes[nc++] = UW(end, 4, ng_gprs[i2]);   // UWOP_SAVE_NONVOL, offset / 8
            codes[nc++] = (u16)((f->save_area + 8 * (u32)i2) / 8);
        }
        if (f->frame / 8 < 0x10000) { codes[nc++] = UW(end, 1, 0); codes[nc++] = (u16)(f->frame / 8); }   // UWOP_ALLOC_LARGE
        else { codes[nc++] = UW(end, 1, 1); codes[nc++] = (u16)f->frame; codes[nc++] = (u16)(f->frame >> 16); }
        codes[nc++] = UW(1, 0, RBP);   // UWOP_PUSH_NONVOL rbp, after the 1-byte push
        #undef UW
        u32 size = 4 + 2 * ((nc + 1) & ~1u);
        if (out) {
            unwind_at[i] = n;
            out[n] = 1;                // version 1, no flags
            out[n + 1] = end;          // size of the prologue
            out[n + 2] = (u8)nc;
            out[n + 3] = 0;            // no frame register
            memset(out + n + 4, 0, size - 4);
            memcpy(out + n + 4, codes, 2 * nc);
        }
        n += size;
    }
    return n;
}

// ---------------------------------------------------------------------------
// Variables for the debug info: which value each named local holds where
// (a forward dataflow over the blocks: a phi of the variable, or the value
// every predecessor agrees on, then the assignments in order), and where
// that value lives: its slot, its register (until its interval ends), or a
// register per leaf.

static void ng_loc(NGen *G, NVar *nv, NLoc loc) {
    if (loc.start >= loc.end) return;
    if (nv->loc_count) {   // extend the previous range when nothing changed
        NLoc *last = &G->locs[G->loc_count - 1];
        if (last->kind == loc.kind && last->reg == loc.reg && last->off == loc.off && last->parent == loc.parent && last->end == loc.start) { last->end = loc.end; return; }
    }
    if (G->loc_count == G->loc_cap) {
        u32 cap = G->loc_cap ? G->loc_cap * 2 : 1024;
        NLoc *l = arena_array(G->arena, NLoc, cap);
        if (G->loc_count) memcpy(l, G->locs, sizeof(NLoc) * G->loc_count);
        G->locs = l;
        G->loc_cap = cap;
    }
    G->locs[G->loc_count++] = loc;
    nv->loc_count++;
}

static NVar *ng_new_var(NGen *G, u32 decl, TypeId type, bool varying, bool param, bool memory) {
    if (G->var_count == G->var_cap) {
        u32 cap = G->var_cap ? G->var_cap * 2 : 256;
        NVar *nv = arena_array(G->arena, NVar, cap);
        if (G->var_count) memcpy(nv, G->vars, sizeof(NVar) * G->var_count);
        G->vars = nv;
        G->var_cap = cap;
    }
    NVar *nv = &G->vars[G->var_count++];
    *nv = (NVar){ G->func_count - 1, decl, type, varying, param, memory, G->loc_count, 0 };
    return nv;
}

static void ng_function(NGen *G, u32 fi) {
    IrFunc *f = G->m->fns[fi];
    G->f = f;
    G->fi = fi;
    if (!f->built || f->broken) { ng_fail(G, 0, "function '%.*s' has no IR", (int)f->name.len, f->name.ptr); return; }
    u64 t0 = time_now_ns();
    nx_function(G, fi);   // native2.c; it reports what it cannot compile
    static int fn_time = -1;   // LANE_FN_TIME=1: each function's time (ms), IR size and name
    if (fn_time < 0) fn_time = getenv("LANE_FN_TIME") != NULL;
    if (fn_time) fprintf(stderr, "F %9.3f %6u %.*s\n", (time_now_ns() - t0) / 1e6, f->inst_count, (int)f->name.len, f->name.ptr);
}

// ---------------------------------------------------------------------------
// Modules: one kernel and everything it calls, in executable memory.

typedef struct NativeKernel {
    NativeFn fn;
    u8      *code;
    u32      code_size;
    u8     **global_table;
    u32     *globals, global_count;   // the module variables the kernel reaches
    u32      param_off[64];
    u32      args_size;
    bool     mem_args;   // arguments in memory layout (the LLVM backend's kernels), not slot layout
} NativeKernel;

static bool native_compile(Checker *c, IrModule *m, u32 kernel_fi, NativeKernel *out) {
    NGen *G = arena_item(c->arena, NGen);
    G->entry_fi = UINT32_MAX;   // kernels are the entries
    G->c = c;
    G->m = m;
    G->t = &c->types;
    G->arena = c->arena;
    G->x.arena = c->arena;
    G->fn_labels = arena_array(c->arena, u32, m->fn_count + 1);
    G->global_table = arena_array(c->arena, u8 *, m->global_count + 1);
    G->global_used = arena_array(c->arena, u8, m->global_count + 1);
    memset(out, 0, sizeof *out);
    u32 entry = native_fn_label(G, kernel_fi);
    for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
        IrFunc *f = m->fns[G->queue[q]];
        SavedCtx saved = ctx_enter(c, f->module, f->unit);
        ng_function(G, G->queue[q]);
        ctx_leave(c, saved);
    }
    if (G->failed) return false;
    if (!x_finish(&G->x)) { diag_emit(c->diags, DIAG_ERROR, 701, 0, 0, 0, "internal: a native label was never placed"); return false; }
    // Code, then unwind data and the function table (offsets from the code's
    // base), so a fault in native code unwinds to the dispatch's handler.
    u32 xdata_at = (G->x.n + 7) & ~7u;
    u32 xdata_size = ng_unwind(G, NULL, NULL);
    u32 pdata_at = (xdata_at + xdata_size + 7) & ~7u;
    u32 total = pdata_at + G->func_count * (u32)sizeof(RUNTIME_FUNCTION);
    u8 *code = VirtualAlloc(NULL, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    memcpy(code, G->x.code, G->x.n);
    u32 *unwind_at = arena_array(c->arena, u32, G->func_count + 1);
    ng_unwind(G, code + xdata_at, unwind_at);
    RUNTIME_FUNCTION *rf = (RUNTIME_FUNCTION *)(code + pdata_at);
    for (u32 i = 0; i < G->func_count; i++) {
        rf[i].BeginAddress = G->funcs[i].start;
        rf[i].EndAddress = G->funcs[i].end;
        rf[i].UnwindData = xdata_at + unwind_at[i];
    }
    DWORD old;
    VirtualProtect(code, total, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), code, G->x.n);
    RtlAddFunctionTable(rf, G->func_count, (DWORD64)(uintptr_t)code);
    out->code = code;
    out->code_size = G->x.n;
    out->fn = (NativeFn)(void *)(code + G->x.labels[entry]);
    IrFunc *k = m->fns[kernel_fi];
    for (u32 i = 0; i < k->param_count && i < 64; i++) {
        out->param_off[i] = param_block_offset(G, k, i);
    }
    out->args_size = param_block_offset(G, k, k->param_count);
    out->global_table = G->global_table;
    out->globals = arena_array(c->arena, u32, m->global_count + 1);
    for (u32 g = 0; g < m->global_count; g++) if (G->global_used[g]) out->globals[out->global_count++] = g;
    return true;
}

// Converts a uniform value from memory layout to its slot layout.
static void native_value_from_mem(NGen *G, TypeId t, const u8 *mem, u8 *slot) {
    NLeaves *ls = leaves(G, t);
    u32 at = 0;
    for (u32 i = 0; i < ls->n; i++) {
        NLeaf *l = &ls->l[i];
        u64 raw = 0;
        memcpy(&raw, mem + l->mem_off, l->mem_size);
        if (l->kind == LF_BOOL) raw = (raw & 0xFF) ? ~0ull : 0;
        else if (l->kind == LF_INT) raw = (u64)norm_int(raw, l->bits, l->sg);
        memcpy(slot + at, &raw, l->size);
        at += l->size;
    }
}
