// prof.c: LANE_PROF=1, a sampling profiler of the compiler itself. A thread
// suspends the registered threads about every half millisecond and records where
// each was; at exit the samples are counted per function (dbghelp, lane.pdb)
// and the heaviest are printed to stderr. For finding where compile time goes.
// (dbghelp.h's SYM_TYPE collides with the checker's: its few declarations by hand, loaded at run time.)
typedef struct ProfSymInfo {
    ULONG SizeOfStruct, TypeIndex;
    ULONG64 Reserved[2];
    ULONG Index, Size;
    ULONG64 ModBase;
    ULONG Flags;
    ULONG64 Value, Address;
    ULONG Register, Scope, Tag, NameLen, MaxNameLen;
    CHAR Name[1];
} ProfSymInfo;
typedef BOOL (WINAPI *ProfSymInitialize)(HANDLE, PCSTR, BOOL);
typedef DWORD (WINAPI *ProfSymSetOptions)(DWORD);
typedef BOOL (WINAPI *ProfSymFromAddr)(HANDLE, DWORD64, PDWORD64, ProfSymInfo *);

#define PROF_MAX_SAMPLES (1u << 21)
#define PROF_MAX_THREADS 64
#define PROF_DEPTH 8
static u64 *prof_samples;
static volatile LONG prof_count;
static HANDLE prof_threads[PROF_MAX_THREADS];
static volatile LONG prof_nthreads;
static volatile LONG prof_stop;
static HANDLE prof_sampler;

// Registers the calling thread for sampling (no-op unless profiling).
static void prof_register_thread(void) {
    if (!prof_samples) return;
    HANDLE h;
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h,
                         THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, 0)) return;
    LONG i = InterlockedIncrement(&prof_nthreads) - 1;
    if (i < PROF_MAX_THREADS) prof_threads[i] = h;
}

static DWORD WINAPI prof_loop(LPVOID arg) {
    (void)arg;
    while (!prof_stop) {
        LONG n = prof_nthreads < PROF_MAX_THREADS ? prof_nthreads : PROF_MAX_THREADS;
        for (LONG t = 0; t < n; t++) {
            HANDLE h = prof_threads[t];
            if (!h || SuspendThread(h) == (DWORD)-1) continue;
            CONTEXT ctx;
            ctx.ContextFlags = CONTEXT_FULL;
            if (GetThreadContext(h, &ctx)) {
                LONG k = InterlockedIncrement(&prof_count) - 1;
                if ((u32)k < PROF_MAX_SAMPLES / PROF_DEPTH) {
                    u64 *out = prof_samples + (u64)k * PROF_DEPTH;
                    memset(out, 0, sizeof(u64) * PROF_DEPTH);
                    for (u32 d = 0; d < PROF_DEPTH; d++) {   // this frame, then its callers
                        out[d] = ctx.Rip;
                        DWORD64 base;
                        PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(ctx.Rip, &base, NULL);
                        if (!rf) break;
                        void *hd;
                        DWORD64 est;
                        RtlVirtualUnwind(0, base, ctx.Rip, rf, &ctx, &hd, &est, NULL);
                        if (!ctx.Rip) break;
                    }
                }
            }
            ResumeThread(h);
        }
        Sleep(0);
        LARGE_INTEGER f, a, b;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&a);
        do { YieldProcessor(); QueryPerformanceCounter(&b); } while ((b.QuadPart - a.QuadPart) * 4000 < f.QuadPart && !prof_stop);
    }
    return 0;
}

typedef struct ProfEntry { u64 addr; u32 count; char name[96]; } ProfEntry;
static int prof_cmp(const void *a, const void *b) {
    const ProfEntry *x = a, *y = b;
    return x->count < y->count ? 1 : x->count > y->count ? -1 : 0;
}

static void prof_report(void) {
    if (!prof_samples) return;
    prof_stop = 1;
    WaitForSingleObject(prof_sampler, INFINITE);
    u32 n = (u32)prof_count < PROF_MAX_SAMPLES / PROF_DEPTH ? (u32)prof_count : PROF_MAX_SAMPLES / PROF_DEPTH;
    const char *focus = getenv("LANE_PROF_CALLERS");   // a function's name: count its callers' (several frames up) instead
    HANDLE proc = GetCurrentProcess();
    HMODULE dh = LoadLibraryA("dbghelp.dll");
    ProfSymInitialize sym_init = dh ? (ProfSymInitialize)(void *)GetProcAddress(dh, "SymInitialize") : NULL;
    ProfSymSetOptions sym_opts = dh ? (ProfSymSetOptions)(void *)GetProcAddress(dh, "SymSetOptions") : NULL;
    ProfSymFromAddr sym_from = dh ? (ProfSymFromAddr)(void *)GetProcAddress(dh, "SymFromAddr") : NULL;
    if (!sym_init || !sym_opts || !sym_from) return;
    sym_opts(0x2 | 0x4);   // SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS
    sym_init(proc, NULL, TRUE);
    u32 cap = 1u << 16;
    ProfEntry *e = calloc(cap, sizeof *e);
    u32 ne = 0;
    for (u32 i = 0; i < n * PROF_DEPTH; i++) {
        if (!focus && i % PROF_DEPTH) continue;
        if (focus && (i % PROF_DEPTH == 0 || !prof_samples[i])) continue;
        char buf[sizeof(ProfSymInfo) + 256];
        ProfSymInfo *si = (ProfSymInfo *)buf;
        si->SizeOfStruct = sizeof(ProfSymInfo);
        si->MaxNameLen = 255;
        DWORD64 disp = 0;
        if (focus) {   // only samples with the focus function below this frame
            bool below = false;
            for (u32 j = i - i % PROF_DEPTH; j < i; j++) {
                if (sym_from(proc, prof_samples[j], &disp, si) && !strcmp(si->Name, focus)) { below = true; break; }
            }
            if (!below) continue;
        }
        u64 start = prof_samples[i];
        const char *name = "?";
        if (sym_from(proc, prof_samples[i], &disp, si)) { start = si->Address; name = si->Name; }
        u32 h = (u32)((start * 0x9E3779B97F4A7C15ull) >> 48) & (cap - 1);
        while (e[h].count && e[h].addr != start) h = (h + 1) & (cap - 1);
        if (!e[h].count) { e[h].addr = start; snprintf(e[h].name, sizeof e[h].name, "%s", name); ne++; }
        e[h].count++;
    }
    qsort(e, cap, sizeof *e, prof_cmp);
    const char *env = getenv("LANE_PROF");
    u32 top = (u32)atoi(env);
    if (top < 10) top = 40;
    fprintf(stderr, "profile: %u samples, %u functions\n", n, ne);
    for (u32 i = 0; i < top && i < cap && e[i].count; i++)
        fprintf(stderr, "  %6.2f%%  %6u  %s\n", 100.0 * e[i].count / (n ? n : 1), e[i].count, e[i].name);
    free(e);
}

static void prof_start(void) {
    const char *env = getenv("LANE_PROF");
    if (!env || !*env) return;
    prof_samples = malloc(sizeof(u64) * PROF_MAX_SAMPLES);
    prof_register_thread();
    prof_sampler = CreateThread(NULL, 0, prof_loop, NULL, 0, NULL);
    SetThreadPriority(prof_sampler, THREAD_PRIORITY_TIME_CRITICAL);
    atexit(prof_report);
}

// LANE_CRASH=1: an unhandled exception prints its code and the stack (symbolized), for debugging the compiler.
static LONG WINAPI prof_crash_filter(EXCEPTION_POINTERS *e) {
    HANDLE proc = GetCurrentProcess();
    HMODULE dh = LoadLibraryA("dbghelp.dll");
    ProfSymInitialize sym_init = dh ? (ProfSymInitialize)(void *)GetProcAddress(dh, "SymInitialize") : NULL;
    ProfSymFromAddr sym_from = dh ? (ProfSymFromAddr)(void *)GetProcAddress(dh, "SymFromAddr") : NULL;
    if (sym_init) sym_init(proc, NULL, TRUE);
    fprintf(stderr, "crash: exception 0x%08lX at %p (thread %lu)\n", e->ExceptionRecord->ExceptionCode,
            e->ExceptionRecord->ExceptionAddress, GetCurrentThreadId());
    CONTEXT ctx = *e->ContextRecord;
    for (u32 d = 0; d < 24 && ctx.Rip; d++) {
        char buf[sizeof(ProfSymInfo) + 256];
        ProfSymInfo *si = (ProfSymInfo *)buf;
        si->SizeOfStruct = sizeof(ProfSymInfo);
        si->MaxNameLen = 255;
        DWORD64 disp = 0;
        if (sym_from && sym_from(proc, ctx.Rip, &disp, si)) fprintf(stderr, "  %s+0x%llx\n", si->Name, (unsigned long long)disp);
        else fprintf(stderr, "  %p\n", (void *)ctx.Rip);
        DWORD64 base;
        PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(ctx.Rip, &base, NULL);
        if (!rf) break;
        void *hd;
        DWORD64 est;
        RtlVirtualUnwind(0, base, ctx.Rip, rf, &ctx, &hd, &est, NULL);
    }
    fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}

static void prof_crash_handler(void) {
    if (getenv("LANE_CRASH")) SetUnhandledExceptionFilter(prof_crash_filter);
}
