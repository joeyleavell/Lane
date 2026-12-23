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

#pragma comment(lib, "synchronization.lib")   // WaitOnAddress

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

// Tables per IR function (and the queue's slots), in chunks made on first use: functions are
// still being made while the front end runs (npar_start).
enum { NPAR_CHUNK = 1024, NPAR_CHUNKS = 4096 };
enum { NPAR_CLAIMED = 1, NPAR_LOWERED = 2, NPAR_QUEUED = 4 };

typedef struct NParSlot { volatile LONG ready; u32 fi; } NParSlot;

typedef struct NParQueue {
    volatile LONG head, tail, pending;
    volatile LONG front_done;            // every function is lowered (or will not be)
    void *volatile state[NPAR_CHUNKS];   // per function: NPAR_* bits
    void *volatile res[NPAR_CHUNKS];     // per function: NParResult
    void *volatile slots[NPAR_CHUNKS];   // the queue
    u32  *retry;                         // functions to compile again once the front end is done
    volatile LONG retry_count;
    u32   retry_cap;
    u32   entry_fi;                      // the program's entry (main), once known
    // Starting before the front end (npar_start): the output's directory and the workers.
    const char *root_key;
    struct NParWorker *W;
    HANDLE *threads;
    u32   nt;
    u64   t_start, early;                // when the workers started; functions compiled before front_done
} NParQueue;

static void *npar_chunk(void *volatile *table, u32 i, u64 item) {
    void *c = table[i / NPAR_CHUNK];
    if (!c) {
        void *n = calloc(NPAR_CHUNK, (size_t)item);
        c = InterlockedCompareExchangePointer((PVOID volatile *)&table[i / NPAR_CHUNK], n, NULL);
        if (c) free(n); else c = n;
    }
    return (u8 *)c + (u64)(i % NPAR_CHUNK) * item;
}
static volatile LONG *npar_state(NParQueue *P, u32 fi) { return npar_chunk(P->state, fi, sizeof(LONG)); }
static struct NParResult *npar_res(NParQueue *P, u32 fi) { return npar_chunk(P->res, fi, sizeof(NParResult)); }
static NParSlot *npar_slot(NParQueue *P, u32 i) { return npar_chunk(P->slots, i, sizeof(NParSlot)); }

static void npar_push(NParQueue *P, u32 fi) {
    if (InterlockedOr(npar_state(P, fi), NPAR_QUEUED) & NPAR_QUEUED) return;
    InterlockedIncrement(&P->pending);
    LONG at = InterlockedIncrement(&P->tail) - 1;
    NParSlot *sl = npar_slot(P, (u32)at);
    sl->fi = fi;
    MemoryBarrier();
    sl->ready = 1;
    WakeByAddressAll((PVOID)&P->tail);
}

// A function the program needs: queued now if it is lowered (or nothing more will be), else when it is.
static void npar_claim(NParQueue *P, u32 fi) {
    LONG old = InterlockedOr(npar_state(P, fi), NPAR_CLAIMED);
    if (old & NPAR_CLAIMED) return;
    if ((old & NPAR_LOWERED) || P->front_done) npar_push(P, fi);
}

// The front end finished lowering fi (Checker.lowered): queued now if the program needs it.
static void npar_lowered(NParQueue *P, u32 fi) {
    LONG old = InterlockedOr(npar_state(P, fi), NPAR_LOWERED);
    if ((old & NPAR_CLAIMED) && !(old & NPAR_LOWERED)) npar_push(P, fi);
}

static bool npar_is_lowered(NParQueue *P, u32 fi) { return P->front_done || (*npar_state(P, fi) & NPAR_LOWERED); }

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
    NParResult *R = npar_res(W->P, fi);
    u64 mark = G->arena->used;
    G->entry_fi = W->P->entry_fi;
    G->par_retry = false;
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
    G->externs = NULL; G->extern_count = G->extern_cap = 0;
    G->failed = false;
    G->gpu_host = false;
    G->last_line = 0;
    ng_function(G, fi);   // (code generation reads the checker's tables, not its current module)
    X86 *x = &G->x;
    if (G->par_retry) {   // it dispatches a kernel the front end has not lowered yet: again, after it
        arena_reset(G->arena, mark);
        static SRWLOCK lock = SRWLOCK_INIT;
        AcquireSRWLockExclusive(&lock);
        NParQueue *P = W->P;
        if ((u32)P->retry_count == P->retry_cap) {
            u32 cap = P->retry_cap ? 2 * P->retry_cap : 64;
            u32 *r = malloc(sizeof(u32) * cap);
            if (P->retry_count) memcpy(r, P->retry, sizeof(u32) * (u32)P->retry_count);
            free(P->retry);
            P->retry = r;
            P->retry_cap = cap;
        }
        P->retry[P->retry_count++] = fi;
        ReleaseSRWLockExclusive(&lock);
        return;
    }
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

// Compiled before the front end met what makes it an entry (its use as a value, its export): it
// does not save its caller's xmm registers (an entry always saves some), and is compiled again.
static bool npar_stale(NGen *G, u32 fi, NParResult *R) {
    return R->done && !R->failed && R->has_func && !R->func.xmms && ng_is_entry(G, fi);
}

static void pt_flush(void);

static DWORD WINAPI npar_loop(LPVOID arg) {
    NParWorker *W = arg;
    NParQueue *P = W->P;
    if (W->spawned) prof_register_thread();
    for (;;) {
        LONG idx = InterlockedIncrement(&P->head) - 1;
        NParSlot *sl = npar_slot(P, (u32)idx);
        bool got = true;
        while (!sl->ready) {
            if (P->front_done && P->pending == 0) {   // nothing in flight: nothing more will be queued
                MemoryBarrier();
                got = sl->ready != 0;
                break;
            }
            LONG seen = P->tail;
            if (seen <= idx) WaitOnAddress(&P->tail, &seen, sizeof seen, 1);   // (until a push, or 1 ms)
        }
        if (!got) break;
        if (!P->front_done) InterlockedIncrement64((volatile LONG64 *)&P->early);
        npar_compile(W, sl->fi);
        InterlockedDecrement(&P->pending);
        WakeByAddressAll((PVOID)&P->tail);
    }
    pt_flush();
    return 0;
}

static void npar_worker_init(NParWorker *W, NGen *main, NParQueue *P) {   // (main: c, m, t, debug_locals)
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
    for (u32 k = 0; k < R->extern_count; k++) ng_record_extern(G, R->externs[k]);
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

// The front end lowered a function (Checker.lowered): the program's entry is claimed as soon as it
// is lowered; any other function waits for a reference to it.
static void npar_on_lowered(void *ctx, Checker *c, u32 fi) {
    NParQueue *P = ctx;
    IrFunc *f = c->ir->fns[fi];
    if (P->root_key && f->kind == FK_FN && !f->is_comptime && !f->is_init && str_eq(f->name, STR("main"))
        && _stricmp(c->modules[f->module]->key, P->root_key) == 0 && P->entry_fi == UINT32_MAX) {
        P->entry_fi = fi;
        npar_claim(P, fi);
    }
    npar_lowered(P, fi);
}

// Starts the workers before the front end (an executable's build): they compile each function the
// program needs as soon as the front end has lowered it. root_key: the output's directory (its main
// is the entry). The NGen fields the workers read are taken from G (c, m, t, debug_locals).
static NParQueue *npar_start(NGen *G, const char *root_key) {   // (G: c, m, t and debug_locals are read)
    NParQueue *P = calloc(1, sizeof *P);
    P->entry_fi = UINT32_MAX;
    P->root_key = root_key;
    P->t_start = time_now_ns();
    P->nt = npar_threads();
    P->W = calloc(P->nt, sizeof *P->W);
    P->threads = calloc(P->nt, sizeof *P->threads);
    for (u32 t = 0; t < P->nt; t++) npar_worker_init(&P->W[t], G, P);
    for (u32 t = 1; t < P->nt; t++) P->W[t].spawned = true;
    for (u32 t = 1; t < P->nt; t++) P->threads[t] = CreateThread(NULL, 64u << 20, npar_loop, &P->W[t], 0, NULL);
    G->c->lowered = npar_on_lowered;
    G->c->lowered_ctx = P;
    return P;
}

// Compiles everything the entry (and the exports) reach into G, as the serial loop does. P: the
// workers npar_start started before the front end, or NULL (started here).
static void npar_generate(NGen *G, const u32 *roots, u32 nroots, NParQueue *P) {
    if (!P) {
        P = calloc(1, sizeof *P);
        P->nt = npar_threads();
        P->W = calloc(P->nt, sizeof *P->W);
        P->threads = calloc(P->nt, sizeof *P->threads);
        P->entry_fi = G->entry_fi;   // (front_done is set below, with pending held: the workers wait for the roots)
        for (u32 t = 0; t < P->nt; t++) npar_worker_init(&P->W[t], G, P);
        for (u32 t = 1; t < P->nt; t++) P->W[t].spawned = true;
        P->t_start = time_now_ns();
        for (u32 t = 1; t < P->nt; t++) P->threads[t] = CreateThread(NULL, 64u << 20, npar_loop, &P->W[t], 0, NULL);
    }
    u64 t0 = time_now_ns();
    G->c->lowered = NULL;
    // The front end is done: functions claimed but never lowered, and those that waited for a kernel,
    // are queued now. (pending holds the workers until this is done.)
    InterlockedIncrement(&P->pending);
    P->entry_fi = G->entry_fi;
    MemoryBarrier();
    P->front_done = 1;
    for (u32 k = 0; k < nroots; k++) npar_claim(P, roots[k]);
    for (u32 fi = 0; fi < G->m->fn_count; fi++) {
        LONG st = *npar_state(P, fi);
        if ((st & NPAR_CLAIMED) && !(st & NPAR_QUEUED)) npar_push(P, fi);
        if ((st & NPAR_QUEUED) && npar_stale(G, fi, npar_res(P, fi))) {
            InterlockedAnd(npar_state(P, fi), ~NPAR_QUEUED);
            npar_push(P, fi);
        }
    }
    for (LONG k = 0; k < P->retry_count; k++) {
        InterlockedAnd(npar_state(P, P->retry[k]), ~NPAR_QUEUED);
        npar_push(P, P->retry[k]);
    }
    InterlockedDecrement(&P->pending);
    WakeByAddressAll((PVOID)&P->tail);
    NParWorker *W = P->W;
    u32 nt = P->nt;
    npar_loop(&W[0]);
    for (u32 t = 1; t < nt; t++) if (P->threads[t]) { WaitForSingleObject(P->threads[t], INFINITE); CloseHandle(P->threads[t]); }
    u64 t1 = time_now_ns();
    // The merge, in the serial backend's order.
    for (u32 q = 0; q < G->queue_count && !G->failed; q++) {
        u32 fi = G->queue[q];
        NParResult *R = npar_res(P, fi);
        // Never queued by a worker (cannot happen), or in a worker's hands when the stale ones were queued again.
        if (!R->done || npar_stale(G, fi, R)) npar_compile(&W[0], fi);
        for (u32 k = 0; k < R->diag_count; k++) {
            NDiag *d = &R->diags[k];
            if (d->code == 705 && G->gpu_host) continue;   // (the GPU host API is reported once)
            diag_emit(G->c->diags, d->sev, d->code, d->file, d->offset, d->length, "%s", d->msg);
        }
        G->gpu_host |= R->gpu_host;
        if (R->failed) { G->failed = true; break; }
        if (!npar_merge(G, fi, R)) break;
    }
    pt_add("par:compile after the front end (wall)", t1 - t0);
    pt_add("par:merge (wall)", time_now_ns() - t1);
    if (getenv("LANE_TIME")) {
        u64 mem = 0;
        for (u32 t = 0; t < nt; t++) mem += W[t].keep.used;
        fprintf(stderr, "P par: %u workers, %llu functions compiled while the front end ran, kept results %.1f MB, retried %ld\n",
                nt, (unsigned long long)P->early, mem / 1e6, P->retry_count);
    }
    // (The workers' arenas hold names the program's symbols point to: kept.)
}

// npar_start for the driver, before the front end (load_program): the workers' state from the checker.
static NParQueue *npar_start_for(Checker *c, IrModule *m, bool debug_locals, const char *root_key) {
    NGen tmp = { 0 };
    tmp.c = c;
    tmp.m = m;
    tmp.t = &c->types;
    tmp.debug_locals = debug_locals;
    return npar_start(&tmp, root_key);
}
