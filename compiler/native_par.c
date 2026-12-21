// native_par.c: the development backend's functions compiled in parallel (lane build).
//
// Workers take functions from a shared queue; a function enters the queue the
// first time any worker's code refers to it (a call, its address, a dispatch),
// so discovery runs in parallel with compilation. Each worker compiles into
// buffers of its own: code from offset 0, labels and fixups of its own (a
// reference to another function is a label of the worker's, left unresolved),
// its own symbols, failure messages, line table and debug variables, and its
// diagnostics wait. The merge then walks the functions in the order the serial
// backend would have reached them (breadth first from the entry, references in
// code order) and appends each to the program: code at the next 64-byte boundary,
// fixups to other functions, relocations against the program's symbols (module
// variables get their place in __lane_globals here, failure messages their place
// in __lane_strings), lines, variables. The object is the same as the serial
// backend's, whatever the threads did. The optimizing passes (--opt) and the JIT
// stay serial.

typedef struct NParResult {
    volatile LONG done;
    bool     failed, gpu_host;
    u8      *code;
    u32      n;
    u32      own_at;                    // where the function's own label is
    struct NWorkerLabel *wl;            // functions referred to, in the order of first reference
    u32      wl_count;
    X86Fixup *ext;                      // fixups to other functions: label is the index in wl
    u32      ext_count;
    X86Reloc *relocs;                   // against syms
    u32      reloc_count;
    NSym    *syms;
    u32      sym_count;
    char    *strings;
    u32      strings_n;
    NFunc    func;
    bool     has_func;
    NLine   *lines;
    u32      line_count;
    NVar    *vars;
    u32      var_count;
    NLoc    *locs;
    u32      loc_count;
    u32     *externs;
    u32      extern_count;
    NDiag   *diags;
    u32      diag_count;
} NParResult;

typedef struct NParQueue {
    u32          *items;
    volatile u8  *ready;
    volatile LONG head, tail, pending;
    volatile LONG *claimed;   // per IR function
    NParResult   *res;        // per IR function
    u32           fn_count;
} NParQueue;

static void npar_claim(NParQueue *P, u32 fi) {
    if (InterlockedCompareExchange(&P->claimed[fi], 1, 0) != 0) return;
    InterlockedIncrement(&P->pending);
    LONG at = InterlockedIncrement(&P->tail) - 1;
    P->items[at] = fi;
    MemoryBarrier();
    P->ready[at] = 1;
}

// A copy of n bytes in the keep arena.
static void *npar_keep(Arena *K, const void *p, u64 n) {
    void *d = arena_push(K, n ? n : 1, 16);
    if (n) memcpy(d, p, (size_t)n);
    return d;
}

typedef struct NParWorker {
    NGen      G;
    Arena     arena;      // scratch: reset after each function
    Arena     keep;       // what lasts until the merge: each function's results, the leaf cache
    NParQueue *P;
    NGen      *main;
    bool       spawned;   // a thread of its own (not the main thread)
} NParWorker;

// One function on a worker: fresh buffers, compiled, its results kept.
static void npar_compile(NParWorker *W, u32 fi) {
    NGen *G = &W->G;
    NParResult *R = &W->P->res[fi];
    u64 mark = G->arena->used;
    memset(&G->x, 0, sizeof G->x);
    G->x.arena = G->arena;
    G->syms = NULL; G->sym_count = G->sym_cap = 0;
    G->strings = NULL; G->strings_n = G->strings_cap = 0;
    G->funcs = NULL; G->func_count = G->func_cap = 0;
    G->lines = NULL; G->line_count = G->line_cap = 0;
    G->vars = NULL; G->var_count = G->var_cap = 0;
    G->locs = NULL; G->loc_count = G->loc_cap = 0;
    G->wl = NULL; G->wl_count = G->wl_cap = 0;
    G->pend = NULL; G->pend_count = G->pend_cap = 0;
    G->extern_count = 0;
    G->failed = false;
    G->gpu_host = false;
    G->last_line = 0;
    ng_function(G, fi);   // (code generation reads the checker's tables, not its current module)
    X86 *x = &G->x;
    R->failed = G->failed;
    R->gpu_host = G->gpu_host;
    R->diag_count = G->pend_count;
    Arena *K = &W->keep;
    #define KEEP(p, n) npar_keep(K, (p), (u64)(n))
    R->diags = KEEP(G->pend, sizeof(NDiag) * G->pend_count);
    if (!G->failed) {
        // Fixups to labels placed here are resolved now (relative: they hold wherever the code goes).
        u32 *wl_of = arena_array(G->arena, u32, x->label_count + 1);
        for (u32 l = 0; l < x->label_count; l++) wl_of[l] = UINT32_MAX;
        for (u32 k = 0; k < G->wl_count; k++) wl_of[G->wl[k].label] = k;
        X86Fixup *ext = arena_array(G->arena, X86Fixup, x->fixup_count + 1);
        u32 next = 0;
        for (u32 i = 0; i < x->fixup_count; i++) {
            X86Fixup fx = x->fixups[i];
            u32 target = x->labels[fx.label];
            if (target != UINT32_MAX) {
                i32 rel = (i32)target - (i32)(fx.at + 4);
                memcpy(x->code + fx.at, &rel, 4);
            } else {
                ext[next++] = (X86Fixup){ fx.at, wl_of[fx.label] };
            }
        }
        u32 self = UINT32_MAX;
        for (u32 k = 0; k < G->wl_count; k++) if (G->wl[k].fi == fi) self = G->wl[k].label;
        R->own_at = self != UINT32_MAX ? x->labels[self] : 0;
        R->ext = KEEP(ext, sizeof(X86Fixup) * next);
        R->ext_count = next;
        R->code = KEEP(x->code, x->n);
        R->n = x->n;
        R->wl = KEEP(G->wl, sizeof *G->wl * G->wl_count);
        R->wl_count = G->wl_count;
        R->relocs = KEEP(x->relocs, sizeof(X86Reloc) * x->reloc_count);
        R->reloc_count = x->reloc_count;
        R->syms = KEEP(G->syms, sizeof(NSym) * G->sym_count);
        R->sym_count = G->sym_count;
        for (u32 k = 0; k < G->sym_count; k++) {   // (extern names were made on the scratch arena)
            const char *nm = R->syms[k].name;
            if (nm == NSYM_DATA || nm == NSYM_GLOBALS || nm == NSYM_STRINGS || nm == NSYM_GLOBAL_REF || nm == NSYM_SPIRV_REF || nm == NSYM_SPIRV_COUNT) continue;
            R->syms[k].name = KEEP(nm, strlen(nm) + 1);
        }
        R->strings = KEEP(G->strings, G->strings_n);
        R->strings_n = G->strings_n;
        R->has_func = G->func_count == 1;
        if (R->has_func) R->func = G->funcs[0];
        R->lines = KEEP(G->lines, sizeof(NLine) * G->line_count);
        R->line_count = G->line_count;
        R->vars = KEEP(G->vars, sizeof(NVar) * G->var_count);
        R->var_count = G->var_count;
        R->locs = KEEP(G->locs, sizeof(NLoc) * G->loc_count);
        R->loc_count = G->loc_count;
        R->externs = KEEP(G->externs, sizeof(u32) * G->extern_count);
        R->extern_count = G->extern_count;
    }
    #undef KEEP
    arena_reset(G->arena, mark);
    MemoryBarrier();
    R->done = 1;
}

static void pt_flush(void);

static DWORD WINAPI npar_loop(LPVOID arg) {
    NParWorker *W = arg;
    NParQueue *P = W->P;
    if (W->spawned) prof_register_thread();
    for (;;) {
        LONG idx = InterlockedIncrement(&P->head) - 1;
        if ((u32)idx >= P->fn_count + 64) break;
        bool got = true;
        while (!P->ready[idx]) {
            if (P->pending == 0) {   // nothing in flight: nothing more will be queued
                MemoryBarrier();
                got = P->ready[idx] != 0;
                break;
            }
            SwitchToThread();
        }
        if (!got) break;
        npar_compile(W, P->items[idx]);
        InterlockedDecrement(&P->pending);
    }
    pt_flush();
    return 0;
}

static void npar_worker_init(NParWorker *W, NGen *main, NParQueue *P) {
    W->arena = arena_reserve(GB(32));
    W->keep = arena_reserve(GB(16));
    W->P = P;
    W->main = main;
    NGen *G = &W->G;
    memset(G, 0, sizeof *G);
    G->c = main->c;
    G->m = main->m;
    G->t = main->t;
    G->arena = &W->arena;
    G->keep = &W->keep;
    G->obj = true;
    G->entry_fi = main->entry_fi;
    G->debug_locals = main->debug_locals;
    G->worker = true;
    G->par = P;
}

// Appends n bytes to the program's code.
static void npar_bytes(X86 *x, const u8 *p, u32 n) {
    if (x->n + n > x->cap) {
        u32 cap = x->cap ? x->cap : 4096;
        while (cap < x->n + n) cap *= 2;
        u8 *c = arena_array(x->arena, u8, cap);
        if (x->n) memcpy(c, x->code, x->n);
        x->code = c;
        x->cap = cap;
    }
    memcpy(x->code + x->n, p, n);
    x->n += n;
}

#define NPAR_GROW(arena, arr, count, cap, extra) do { \
        if ((count) + (extra) > (cap)) { \
            u32 nc_ = (cap) ? (cap) : 64; \
            while (nc_ < (count) + (extra)) nc_ *= 2; \
            void *n_ = arena_push((arena), sizeof(*(arr)) * (u64)nc_, 16); \
            if (count) memcpy(n_, (arr), sizeof(*(arr)) * (count)); \
            *(void **)&(arr) = n_; \
            (cap) = nc_; \
        } \
    } while (0)

// Kernel fi's SPIR-V at `lanes`, made (as n2_gpu_spirv does) and placed in the module's data;
// NULL (reported) if it cannot be made.
static IrFunc *npar_spirv(NGen *G, u32 fi, u32 lanes) {
    IrFunc *k = G->m->fns[fi];
    if (k->spv_data_at) return k;
    u32 errors = G->c->diags->error_count;
    if (!kernel_spirv(G->c, G->m, fi, lanes)) {
        if (G->c->diags->error_count == errors) ng_fail(G, 0, "this kernel as SPIR-V");
        G->failed = true;
        return NULL;
    }
    u64 at = data_reserve(G->m, (u64)k->spv_count * 4, 4);
    memcpy(G->m->data + at, k->spv_words, (size_t)k->spv_count * 4);
    k->spv_data_at = (u32)at + 1;
    return k;
}

// Appends a compiled function to the program (G, the serial generator's state). False: it failed
// (a kernel's SPIR-V, reported).
static bool npar_merge(NGen *G, u32 fi, NParResult *R) {
    X86 *x = &G->x;
    while (x->n % 64) x_byte(x, 0xCC);   // functions 64-byte aligned, as nx_function places them
    u32 base = x->n;
    npar_bytes(x, R->code, R->n);
    x->labels[native_fn_label(G, fi)] = base + R->own_at;
    u32 *gl = arena_array(G->arena, u32, R->wl_count + 1);
    for (u32 k = 0; k < R->wl_count; k++) gl[k] = native_fn_label(G, R->wl[k].fi);   // queued in first-reference order
    NPAR_GROW(G->arena, x->fixups, x->fixup_count, x->fixup_cap, R->ext_count);
    for (u32 i = 0; i < R->ext_count; i++) x->fixups[x->fixup_count++] = (X86Fixup){ base + R->ext[i].at, gl[R->ext[i].label] };
    // Symbols: the worker's, as the program's.
    u32 *gsym = arena_array(G->arena, u32, R->sym_count + 1);
    u32 strings_base = G->strings_n;
    for (u32 k = 0; k < R->sym_count; k++) {
        const char *n = R->syms[k].name;
        gsym[k] = n == NSYM_SPIRV_COUNT ? UINT32_MAX : n == NSYM_SPIRV_REF ? ng_sym(G, NSYM_DATA, G->m->data)
                : ng_sym(G, n == NSYM_GLOBAL_REF ? NSYM_GLOBALS : n, R->syms[k].jit);   // (in the serial backend's order)
    }
    NPAR_GROW(G->arena, x->relocs, x->reloc_count, x->reloc_cap, R->reloc_count);
    for (u32 i = 0; i < R->reloc_count; i++) {
        X86Reloc r = R->relocs[i];
        const char *n = R->syms[r.sym].name;
        u32 sym = gsym[r.sym];
        if (n == NSYM_GLOBAL_REF) {   // module variable r.addend: its place in the globals block
            u32 g = (u32)r.addend;
            G->global_used[g] = 1;
            if (!G->global_off[g]) {
                u64 size = type_size(G->c, G->m->globals[g].type);
                G->global_off[g] = G->globals_size + 1;
                G->globals_size += (u32)((size + 15) & ~15ull);
            }
            r.addend = G->global_off[g] - 1;
        } else if (n == NSYM_SPIRV_REF || n == NSYM_SPIRV_COUNT) {   // a kernel's SPIR-V: made and placed the first time
            IrFunc *k = npar_spirv(G, (u32)r.addend, (u32)((u64)r.addend >> 32));
            if (!k) return false;
            if (n == NSYM_SPIRV_COUNT) {   // its length, written into the code (no relocation)
                u64 count = k->spv_count;
                memcpy(x->code + base + r.at, &count, 8);
                continue;
            }
            r.addend = k->spv_data_at - 1;
        } else if (n == NSYM_STRINGS || strcmp(n, NSYM_STRINGS) == 0) {
            r.addend += strings_base;
        }
        memcpy(x->code + base + r.at, &r.addend, 8);   // (an ADDR64's addend is in the code)
        x->relocs[x->reloc_count++] = (X86Reloc){ base + r.at, sym, r.addend };
    }
    if (R->strings_n) {
        NPAR_GROW(G->arena, G->strings, G->strings_n, G->strings_cap, R->strings_n);
        memcpy(G->strings + G->strings_n, R->strings, R->strings_n);
        G->strings_n += R->strings_n;
    }
    for (u32 k = 0; k < R->extern_count; k++) {
        bool seen = false;
        for (u32 j = 0; j < G->extern_count; j++) seen |= G->externs[j] == R->externs[k];
        if (!seen && G->extern_count < ARRAY_COUNT(G->externs)) G->externs[G->extern_count++] = R->externs[k];
    }
    u32 line_base = G->line_count, loc_base = G->loc_count;
    NPAR_GROW(G->arena, G->lines, G->line_count, G->line_cap, R->line_count);
    for (u32 k = 0; k < R->line_count; k++) G->lines[G->line_count++] = (NLine){ base + R->lines[k].offset, R->lines[k].line };
    if (R->has_func) {
        NPAR_GROW(G->arena, G->funcs, G->func_count, G->func_cap, 1);
        NFunc nf = R->func;
        nf.start += base; nf.prolog_end += base; nf.end += base;
        nf.line_first += line_base;
        G->funcs[G->func_count++] = nf;
    }
    NPAR_GROW(G->arena, G->locs, G->loc_count, G->loc_cap, R->loc_count);
    for (u32 k = 0; k < R->loc_count; k++) {
        NLoc l = R->locs[k];
        l.start += base; l.end += base;
        G->locs[G->loc_count++] = l;
    }
    NPAR_GROW(G->arena, G->vars, G->var_count, G->var_cap, R->var_count);
    for (u32 k = 0; k < R->var_count; k++) {
        NVar v = R->vars[k];
        v.func = G->func_count - 1;
        v.loc_first += loc_base;
        G->vars[G->var_count++] = v;
    }
    return true;
}

// How many threads compile: LANE_THREADS, else one per physical core (a second thread on a core
// slows the longest function, which bounds the whole: the editor's 24 threads were 20% slower than 12).
static u32 npar_threads(void) {
    const char *env = getenv("LANE_THREADS");
    if (env && *env) { u32 n = (u32)atoi(env); return n ? (n > 64 ? 64 : n) : 1; }
    u32 cores = 0;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    u8 *buf = len ? malloc(len) : NULL;
    if (buf && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        for (DWORD at = 0; at < len;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + at);
            cores++;
            at += e->Size;
        }
    }
    free(buf);
    if (!cores) cores = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return cores ? (cores > 64 ? 64 : cores) : 1;
}

// Compiles everything the entry (and the exports) reach into G, as the serial loop does.
static void npar_generate(NGen *G, const u32 *roots, u32 nroots) {
    IrModule *m = G->m;
    Arena *A = G->arena;
    NParQueue *P = arena_item(A, NParQueue);
    P->fn_count = m->fn_count;
    P->items = arena_array(A, u32, m->fn_count + 64);
    P->ready = arena_array(A, u8, m->fn_count + 128);
    P->claimed = arena_array(A, LONG, m->fn_count + 1);
    P->res = arena_array(A, NParResult, m->fn_count + 1);
    for (u32 k = 0; k < nroots; k++) npar_claim(P, roots[k]);
    // (Every IR function's line table before the threads start: they are made on first use.)
    for (u32 mi = 0; mi < G->c->module_count; mi++) {
        Module *mod = G->c->modules[mi];
        for (u32 u = 0; u < mod->unit_count; u++) unit_line_starts(G->arena, &mod->units[u]);
    }
    u64 t0 = time_now_ns();
    u32 nt = npar_threads();
    NParWorker *W = calloc(nt, sizeof *W);
    HANDLE *th = calloc(nt, sizeof *th);
    for (u32 t = 0; t < nt; t++) npar_worker_init(&W[t], G, P);
    for (u32 t = 1; t < nt; t++) W[t].spawned = true;
    for (u32 t = 1; t < nt; t++) th[t] = CreateThread(NULL, 64u << 20, npar_loop, &W[t], 0, NULL);
    npar_loop(&W[0]);
    for (u32 t = 1; t < nt; t++) if (th[t]) { WaitForSingleObject(th[t], INFINITE); CloseHandle(th[t]); }
    free(th);
    u64 t1 = time_now_ns();
    // The merge, in the serial backend's order.
    for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
        u32 fi = G->queue[q];
        NParResult *R = &P->res[fi];
        if (!R->done) npar_compile(&W[0], fi);   // (never queued by a worker: cannot happen, but compiled here if so)
        for (u32 k = 0; k < R->diag_count; k++) {
            NDiag *d = &R->diags[k];
            if (d->code == 705 && G->gpu_host) continue;   // (the GPU host API is reported once)
            diag_emit(G->c->diags, d->sev, d->code, d->file, d->offset, d->length, "%s", d->msg);
        }
        G->gpu_host |= R->gpu_host;
        if (R->failed) { G->failed = true; break; }
        if (!npar_merge(G, fi, R)) break;
    }
    pt_add("par:compile (wall)", t1 - t0);
    if (getenv("LANE_TIME")) { u64 mem = 0; for (u32 t = 0; t < nt; t++) mem += W[t].keep.used; fprintf(stderr, "P par: workers' kept results %.1f MB\n", mem / 1e6); }
    pt_add("par:merge (wall)", time_now_ns() - t1);
    free(W);   // (the workers' arenas hold names the program's symbols point to: kept)
}
