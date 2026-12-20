// lane_cpu.c: the CPU runtime Lane executables link against.
//
//   - the entry point: checks the CPU, sets MXCSR, runs the program's main
//     and reports a failure (a bounds check, an expect, unreachable code)
//   - the helpers native code calls (lane_cpu_helpers.h)
//   - std.mem arenas and std.io printing
//   - std.cpu pools: cpu.dispatch runs a kernel's workgroups on worker
//     threads; the gangs of a workgroup that uses group_barrier run as
//     fibers, so every gang reaches a barrier before any continues
//
// Built by build.bat into bin\lane_cpu.obj (static CRT).

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lane_cpu_helpers.h"
#include "lane_os.h"
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")   // CommandLineToArgvW
#include <immintrin.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#pragma comment(lib, "synchronization.lib")   // WaitOnAddress

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

static void guarantee_stack(void);

// The program's main, compiled by `lane build`.
extern void lane_main(u8 *args, u8 *ret, LaneCtx *ctx, u8 *mask);

static u32 g_csr_ftz, g_csr_default;

static void ctx_init(LaneCtx *ctx) {
    memset(ctx, 0, sizeof *ctx);
    ctx->csr_ftz = g_csr_ftz;
    ctx->csr_default = g_csr_default;
}

// ---------------------------------------------------------------------------
// std.mem

typedef struct LaneArena {
    u64 base, reserved, committed, used;
} LaneArena;

LaneArena lane_arena_reserve(u64 size) {
    LaneArena a = { (u64)(uintptr_t)VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_READWRITE), size, 0, 0 };
    if (!a.base) {
        fprintf(stderr, "error: cannot reserve %llu bytes of address space\n", (unsigned long long)size);
        ExitProcess(101);
    }
    return a;
}

void lane_arena_release(LaneArena *a) {
    if (a->base) VirtualFree((void *)(uintptr_t)a->base, 0, MEM_RELEASE);
    memset(a, 0, sizeof *a);
}

u8 *lane_arena_push(LaneArena *a, u64 size, u64 align) {
    if (!align) align = 1;
    u64 start = (a->used + align - 1) & ~(align - 1);
    if (start + size > a->reserved) {
        fprintf(stderr, "error: arena is out of reserved space (%llu bytes)\n", (unsigned long long)a->reserved);
        ExitProcess(101);
    }
    if (start + size > a->committed) {
        u64 commit = ((start + size + 0xffff) & ~0xffffull) - a->committed;
        if (a->committed + commit > a->reserved) commit = a->reserved - a->committed;
        if (!VirtualAlloc((void *)(uintptr_t)(a->base + a->committed), commit, MEM_COMMIT, PAGE_READWRITE)) {
            fprintf(stderr, "error: out of memory\n");
            ExitProcess(101);
        }
        a->committed += commit;
    }
    a->used = start + size;
    return (u8 *)(uintptr_t)(a->base + start);
}

// Like lane_arena_push, but NULL when the arena is full (std.fs reports too_large).
static void *lane_arena_try_push(void *ctx, u64 size) {
    LaneArena *a = ctx;
    u64 start = (a->used + 15) & ~15ull;
    if (start + size > a->reserved || start + size < start) return NULL;
    return lane_arena_push(a, size, 16);
}

// ---------------------------------------------------------------------------
// std.fs and std.os (lane_os.h)

typedef struct LaneSlice {
    uint8_t *ptr;
    u64      len;
} LaneSlice;

u32 lane_fs_read(LaneArena *a, LaneSlice *path, LaneSlice *out) {
    return lane_os_read_file((const char *)path->ptr, path->len, lane_arena_try_push, a, &out->ptr, &out->len);
}

u32 lane_fs_write(LaneSlice *path, LaneSlice *data) {
    return lane_os_write_file((const char *)path->ptr, path->len, data->ptr, data->len);
}

LaneSlice lane_os_args(LaneArena *a) {
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    LaneOsStr *list = NULL;
    u64 n = 0;
    if (argv) {
        if (!lane_os_args_from(argv, argc, lane_arena_try_push, a, &list, &n)) { list = NULL; n = 0; }
        LocalFree(argv);
    }
    return (LaneSlice){ (uint8_t *)list, n };
}

u32 lane_os_env(LaneArena *a, LaneSlice *name, LaneSlice *out) {
    return (u32)lane_os_env_get((const char *)name->ptr, name->len, lane_arena_try_push, a, &out->ptr, &out->len);
}

// ---------------------------------------------------------------------------
// std.io

typedef struct LaneStr {
    const char *ptr;
    u64         len;
} LaneStr;

void lane_print(LaneStr *s) { fwrite(s->ptr, 1, (size_t)s->len, stdout); }
void lane_print_i64(int64_t v) { printf("%lld", (long long)v); }
void lane_print_u64(u64 v) { printf("%llu", (unsigned long long)v); }
uint64_t lane_time_ns(void) {
    static LARGE_INTEGER freq;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (uint64_t)((double)t.QuadPart * 1e9 / (double)freq.QuadPart);
}

void lane_print_f64(double v) {   // under the default MXCSR: DAZ would print a denormal as 0
    char buf[64];
    u64 n;
    NH_DEFAULT_CSR(n = lane_os_fmt_f64(buf, sizeof buf, v, 0, 9));
    fwrite(buf, 1, (size_t)n, stdout);
}

// std.cpu: atomics
u32 lane_atomic_load_32(u32 *p, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_LOAD, 4, p, 0, 0, o); }
u64 lane_atomic_load_64(u64 *p, u32 o) { return lane_os_atomic(LANE_ATOMIC_LOAD, 8, p, 0, 0, o); }
void lane_atomic_store_32(u32 *p, u32 v, u32 o) { lane_os_atomic(LANE_ATOMIC_STORE, 4, p, v, 0, o); }
void lane_atomic_store_64(u64 *p, u64 v, u32 o) { lane_os_atomic(LANE_ATOMIC_STORE, 8, p, v, 0, o); }
u32 lane_atomic_add_32(u32 *p, u32 v, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_ADD, 4, p, v, 0, o); }
u64 lane_atomic_add_64(u64 *p, u64 v, u32 o) { return lane_os_atomic(LANE_ATOMIC_ADD, 8, p, v, 0, o); }
u32 lane_atomic_exchange_32(u32 *p, u32 v, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_EXCHANGE, 4, p, v, 0, o); }
u64 lane_atomic_exchange_64(u64 *p, u64 v, u32 o) { return lane_os_atomic(LANE_ATOMIC_EXCHANGE, 8, p, v, 0, o); }
u32 lane_atomic_cas_32(u32 *p, u32 e, u32 d, u32 o) { return (u32)lane_os_atomic(LANE_ATOMIC_CAS, 4, p, e, d, o); }
u64 lane_atomic_cas_64(u64 *p, u64 e, u64 d, u32 o) { return lane_os_atomic(LANE_ATOMIC_CAS, 8, p, e, d, o); }

// ---------------------------------------------------------------------------
// std.cpu: threads (cpu.spawn, cpu.join) and C callbacks

static void report_failure(LaneCtx *ctx);

typedef struct LaneThread {
    LaneFn  fn;      // the compiler's spawn wrapper: one parameter, the block of arguments
    u8     *block;
    HANDLE  handle;
    LaneCtx ctx;
} LaneThread;

static DWORD WINAPI lane_thread_main(void *p) {
    LaneThread *t = p;
    guarantee_stack();
    _mm_setcsr(g_csr_ftz);   // Lane's context on every thread: f32 denormals flushed
    ctx_init(&t->ctx);
    u32 mask[LANE_CPU_LANES];
    for (u32 i = 0; i < LANE_CPU_LANES; i++) mask[i] = 0xFFFFFFFFu;
    u8 args[8];
    memcpy(args, &t->block, 8);
    t->fn(args, NULL, &t->ctx, (u8 *)mask);
    return 0;
}

u64 lane_thread_spawn(LaneFn fn, u8 *block) {
    LaneThread *t = calloc(1, sizeof *t);
    if (!t) return 0;
    t->fn = fn;
    t->block = block;
    t->handle = CreateThread(NULL, 64u << 20, lane_thread_main, t, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (!t->handle) {
        fprintf(stderr, "error: cpu.spawn could not start a thread\n");
        exit(101);
    }
    return (u64)(uintptr_t)t;
}

// A failure in the thread fails the program there, as a failing kernel does.
u32 lane_thread_join(u64 handle) {
    LaneThread *t = (LaneThread *)(uintptr_t)handle;
    if (!t || !t->handle) return 0;
    WaitForSingleObject(t->handle, INFINITE);
    CloseHandle(t->handle);
    t->handle = NULL;
    u32 failed = t->ctx.failed;
    if (failed) {
        fflush(stdout);
        report_failure(&t->ctx);
        exit(101);
    }
    free(t);
    return 0;
}

// C callbacks: a fixed set of C functions, each standing for one Lane
// function (an extern "C" fn with a body). Integer and pointer arguments only,
// in the Windows x64 convention; desc: [count, result, each argument], each
// a width in bits, | 0x80 when signed (result 0: none).
typedef struct LaneCb { LaneFn fn; u8 desc[24]; } LaneCb;
enum { LANE_CB_MAX = 64 };
static LaneCb g_cbs[LANE_CB_MAX];
static volatile LONG g_cb_count;

static u64 lane_cb_norm(u64 v, u8 code) {
    u32 bits = code & 0x7F;
    if (!bits || bits >= 64) return v;
    u64 m = (1ull << bits) - 1;
    v &= m;
    if ((code & 0x80) && (v >> (bits - 1)) & 1) v |= ~m;
    return v;
}

static u64 lane_cb_run(u32 k, const u64 *a) {
    LaneCb *cb = &g_cbs[k];
    u8 args[16 * 8];
    u32 off = 0;
    for (u32 i = 0; i < cb->desc[0] && i < 16; i++) {   // the slot layout: 4 or 8 bytes a value
        u64 v = lane_cb_norm(a[i], cb->desc[2 + i]);
        u32 size = (cb->desc[2 + i] & 0x7F) > 32 ? 8 : 4;
        memcpy(args + off, &v, size);
        off += size;
    }
    u32 csr = _mm_getcsr();
    _mm_setcsr(g_csr_ftz);
    LaneCtx ctx;
    ctx_init(&ctx);
    u32 mask[LANE_CPU_LANES];
    for (u32 i = 0; i < LANE_CPU_LANES; i++) mask[i] = 0xFFFFFFFFu;
    u64 r = 0;
    cb->fn(args, (u8 *)&r, &ctx, (u8 *)mask);
    _mm_setcsr(csr);
    if (ctx.failed) {
        fflush(stdout);
        report_failure(&ctx);
        exit(101);
    }
    return lane_cb_norm(r, cb->desc[1]);
}

#define LANE_CB(k) static u64 lane_cb_##k(u64 a0, u64 a1, u64 a2, u64 a3, u64 a4, u64 a5, u64 a6, u64 a7, \
    u64 a8, u64 a9) { u64 a[10] = { a0, a1, a2, a3, a4, a5, a6, a7, a8, a9 }; return lane_cb_run(k, a); }
#define LANE_CB8(k) LANE_CB(k##0) LANE_CB(k##1) LANE_CB(k##2) LANE_CB(k##3) LANE_CB(k##4) LANE_CB(k##5) \
    LANE_CB(k##6) LANE_CB(k##7)
LANE_CB8(0) LANE_CB8(1) LANE_CB8(2) LANE_CB8(3) LANE_CB8(4) LANE_CB8(5) LANE_CB8(6) LANE_CB8(7)
#define LANE_CBP8(k) lane_cb_##k##0, lane_cb_##k##1, lane_cb_##k##2, lane_cb_##k##3, lane_cb_##k##4, lane_cb_##k##5, \
    lane_cb_##k##6, lane_cb_##k##7
static void *const g_cb_fns[LANE_CB_MAX] = {
    LANE_CBP8(0), LANE_CBP8(1), LANE_CBP8(2), LANE_CBP8(3), LANE_CBP8(4), LANE_CBP8(5), LANE_CBP8(6), LANE_CBP8(7),
};

void *lane_c_callback(LaneFn fn, const u8 *desc) {
    for (LONG k = 0; k < g_cb_count; k++) if (g_cbs[k].fn == fn) return g_cb_fns[k];
    LONG k = InterlockedIncrement(&g_cb_count) - 1;
    if (k >= LANE_CB_MAX) {
        fprintf(stderr, "error: more than %d C callbacks\n", LANE_CB_MAX);
        exit(101);
    }
    g_cbs[k].fn = fn;
    memcpy(g_cbs[k].desc, desc, sizeof g_cbs[k].desc);
    return g_cb_fns[k];
}

// std.str
u64 lane_fmt_f64(LaneSlice *buf, double v, u32 mode, u32 precision) {
    u64 n;
    NH_DEFAULT_CSR(n = lane_os_fmt_f64((char *)buf->ptr, buf->len, v, mode, precision));
    return n;
}

u32 lane_parse_f64(LaneSlice *text, double *out) {
    int ok;
    NH_DEFAULT_CSR(ok = lane_os_parse_f64((const char *)text->ptr, text->len, out));
    return (u32)ok;
}

// ---------------------------------------------------------------------------
// Fibers: the gangs of one workgroup on one thread

typedef struct GangFiber {
    void *fiber;
    int   done;
    u32   gang;
    struct Worker *w;
} GangFiber;

typedef struct Worker {
    // Written by the dispatching thread to start this worker: alone on a line.
    _Alignas(64) volatile LONG64 go;    // the dispatch generation to work on
    volatile LONG  sleeping;            // in WaitOnAddress (else spinning or working)
    _Alignas(64) HANDLE thread;
    u32        index;
    void      *main_fiber;
    GangFiber  gangs[64];
    LaneCtx    ctx[64];
    u32        masks[64][LANE_CPU_LANES];
    u8        *shared;
    u32        shared_cap;
    LaneCtx   *failed;     // this worker's first failure
    struct Pool *pool;
} Worker;

static __declspec(thread) Worker *t_worker;   // while gangs run as fibers

void lane_gang_yield(void) {
    if (t_worker && t_worker->main_fiber) SwitchToFiber(t_worker->main_fiber);
}

// ---------------------------------------------------------------------------
// std.cpu: pools

typedef struct Pool {
    // Set by the dispatching thread before workers start; read-only while they run.
    Worker             *workers;
    u32                 count;          // threads, the calling one included (workers[0])
    LONG64              generation;     // bumped for each dispatch
    const LaneDispatch *job;
    u32                 group_count[3], total_groups, gangs, group_lanes;
    u32                 chunk, chunks;  // workgroups taken at a time; how many such chunks
    LaneCtx             failure;
    // Written while a dispatch runs: each on its own cache line.
    _Alignas(64) volatile LONG next_chunk;
    _Alignas(64) volatile LONG done;    // helpers that finished the current job
    _Alignas(64) volatile LONG fail_group;   // the lowest workgroup that failed, or LONG_MAX
    SRWLOCK             fail_lock;
    _Alignas(64) u32    pad;
    // Per gang slot of a workgroup, computed once per dispatch: local ids and the mask.
    u32               (*gang_local)[3][LANE_CPU_LANES];
    u32               (*gang_mask)[LANE_CPU_LANES];
    u32                 gang_cap;
} Pool;

static Pool *g_pool;   // the last pool created: dispatches that name none use it

// The ids of gang `gang` of the workgroup at group_id, from the per-dispatch
// tables: copies and adds, as 32-byte stores (the kernel reads each id
// vector with one 32-byte load, which a store of the same size forwards).
// AVX2 is checked at startup.
#ifdef __clang__
__attribute__((target("avx2")))
#endif
static void gang_setup(Pool *p, Worker *w, u32 slot, u32 gang, const u32 group_id[3]) {
    const LaneDispatch *j = p->job;
    LaneCtx *ctx = &w->ctx[slot];
    ctx->failed = 0;
    ctx->shared = w->shared;
    ctx->subgroup = gang;
    ctx->csr_ftz = g_csr_ftz;
    ctx->csr_default = g_csr_default;
    ctx->gang_end = 0;   // one gang; run_group widens it
    ctx->group_end = 0;  // one workgroup; run_groups widens it
    ctx->gang_local = &p->gang_local[0][0][0];
    ctx->gang_mask = &p->gang_mask[0][0];
    for (u32 d = 0; d < 3; d++) {
        ctx->group_base[d] = group_id[d] * j->group[d];
        ctx->group_id[d] = group_id[d];
        ctx->group_count[d] = p->group_count[d];
        __m256i local = _mm256_loadu_si256((const __m256i *)p->gang_local[gang][d]);
        _mm256_storeu_si256((__m256i *)ctx->local_id[d], local);
        _mm256_storeu_si256((__m256i *)ctx->global_id[d], _mm256_add_epi32(local, _mm256_set1_epi32((int)(group_id[d] * j->group[d]))));
    }
    _mm256_storeu_si256((__m256i *)w->masks[slot], _mm256_loadu_si256((const __m256i *)p->gang_mask[gang]));
    _mm256_zeroupper();
}

// Keeps the failure of the lowest workgroup: groups above it are skipped,
// groups below it still run, so the report is the interpreter's (which runs
// workgroups in order and stops at the first failure), whatever the timing.
static void record_failure(Pool *p, LaneCtx *ctx, u32 gi) {
    AcquireSRWLockExclusive(&p->fail_lock);
    if ((LONG)gi < p->fail_group) {
        p->failure = *ctx;
        InterlockedExchange(&p->fail_group, (LONG)gi);
    }
    ReleaseSRWLockExclusive(&p->fail_lock);
}

// A gang's fiber lives as long as its worker: each time it is switched to
// with done == 0 it runs the current job's gang once.
static void WINAPI gang_fiber_main(void *arg) {
    GangFiber *g = arg;
    Worker *w = g->w;
    for (;;) {
        _mm_setcsr(g_csr_ftz);
        w->pool->job->fn(w->pool->job->args, NULL, &w->ctx[g->gang], (u8 *)w->masks[g->gang]);
        g->done = 1;
        SwitchToFiber(w->main_fiber);
    }
}

static void run_group(Pool *p, Worker *w, u32 gi) {
    const LaneDispatch *j = p->job;
    u32 group_id[3] = { gi % p->group_count[0], (gi / p->group_count[0]) % p->group_count[1],
                        gi / (p->group_count[0] * p->group_count[1]) };
    if (w->shared) memset(w->shared, 0, j->shared_size);
    if (!j->barrier || p->gangs == 1) {
        // One call for the workgroup: the kernel steps through its gangs itself.
        gang_setup(p, w, 0, 0, group_id);
        w->ctx[0].gang_end = p->gangs;
        j->fn(j->args, NULL, &w->ctx[0], (u8 *)w->masks[0]);
        if (w->ctx[0].failed) record_failure(p, &w->ctx[0], gi);
        return;
    }
    // Barriers: one fiber per gang; each round runs every gang to its next barrier.
    for (u32 g = 0; g < p->gangs; g++) {
        gang_setup(p, w, g, g, group_id);
        if (!w->gangs[g].fiber) {
            w->gangs[g] = (GangFiber){ NULL, 0, g, w };
            w->gangs[g].fiber = CreateFiberEx(64 * 1024, 4 << 20, FIBER_FLAG_FLOAT_SWITCH, gang_fiber_main, &w->gangs[g]);
        }
        w->gangs[g].done = 0;
    }
    u32 remaining = p->gangs;
    t_worker = w;
    while (remaining) {
        for (u32 g = 0; g < p->gangs; g++) {
            if (w->gangs[g].done) continue;
            SwitchToFiber(w->gangs[g].fiber);
            if (w->gangs[g].done) remaining--;
        }
    }
    t_worker = NULL;
    for (u32 g = 0; g < p->gangs; g++) {
        if (w->ctx[g].failed) { record_failure(p, &w->ctx[g], gi); break; }
    }
}

// Workgroups first .. last - 1 in one call, when the kernel can go from one
// to the next itself: one-dimensional workgroups of whole gangs in a
// one-dimensional grid, without barriers or shared memory (so nothing is
// reset between them). Saves the ids' divisions, gang_setup and the call
// with its entry and exit, per workgroup.
static int run_groups(Pool *p, Worker *w, u32 first, u32 last) {
    const LaneDispatch *j = p->job;
    if (j->barrier || j->shared_size || j->group[1] != 1 || j->group[2] != 1 || j->group[0] % LANE_CPU_LANES ||
        p->group_count[1] != 1 || p->group_count[2] != 1)
        return 0;
    u32 group_id[3] = { first, 0, 0 };
    gang_setup(p, w, 0, 0, group_id);
    w->ctx[0].gang_end = p->gangs;
    w->ctx[0].group_end = last;
    j->fn(j->args, NULL, &w->ctx[0], (u8 *)w->masks[0]);
    if (w->ctx[0].failed) record_failure(p, &w->ctx[0], w->ctx[0].group_id[0]);   // the workgroup it stopped in
    return 1;
}

// Takes chunks of workgroups until none are left (or a gang failed).
static void work(Pool *p, Worker *w) {
    if (p->job->shared_size > w->shared_cap) {
        free(w->shared);
        w->shared = calloc(1, p->job->shared_size);
        w->shared_cap = p->job->shared_size;
    }
    if (!p->job->shared_size) { free(w->shared); w->shared = NULL; w->shared_cap = 0; }
    if (p->job->barrier && !w->main_fiber) w->main_fiber = ConvertThreadToFiberEx(NULL, FIBER_FLAG_FLOAT_SWITCH);
    for (;;) {
        LONG c = InterlockedIncrement(&p->next_chunk) - 1;
        if ((u32)c >= p->chunks) return;
        u32 first = (u32)c * p->chunk, last = first + p->chunk;
        if (last > p->total_groups) last = p->total_groups;
        if ((LONG)first > p->fail_group) return;   // chunks come in order: the rest are above it too
        if (run_groups(p, w, first, last)) continue;
        for (u32 gi = first; gi < last && (LONG)gi < p->fail_group; gi++) run_group(p, w, gi);
    }
}

// About 30 microseconds of spinning before a worker sleeps: back-to-back
// dispatches find it awake.
enum { SPIN_TICKS = 100000 };

static DWORD WINAPI worker_main(void *arg) {
    Worker *w = arg;
    Pool *p = w->pool;
    guarantee_stack();
    _mm_setcsr(g_csr_ftz);
    LONG64 seen = 0;
    for (;;) {
        u64 start = __rdtsc();
        while (w->go == seen && __rdtsc() - start < SPIN_TICKS) _mm_pause();
        while (w->go == seen) {
            InterlockedExchange(&w->sleeping, 1);   // a full barrier: the dispatcher sees it, or WaitOnAddress sees go change
            WaitOnAddress(&w->go, &seen, sizeof seen, INFINITE);
            InterlockedExchange(&w->sleeping, 0);
        }
        seen = w->go;
        work(p, w);
        InterlockedIncrement(&p->done);
    }
}

// The physical cores in the order workers get them: starting after the
// calling thread's core, which comes last. Each as the affinity of all its
// logical processors (SMT siblings). Returns how many.
static u32 core_order(GROUP_AFFINITY *out, u32 cap) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    u8 *buf = malloc(len ? len : 1);
    if (!buf || !GetLogicalProcessorInformationEx(RelationProcessorCore, (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)buf, &len)) { free(buf); return 0; }
    GROUP_AFFINITY cores[512];
    u32 ncores = 0;
    for (DWORD at = 0; at < len && ncores < 512;) {
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *info = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + at);
        cores[ncores] = info->Processor.GroupMask[0];
        memset(cores[ncores].Reserved, 0, sizeof cores[ncores].Reserved);
        ncores++;
        at += info->Size;
    }
    free(buf);
    PROCESSOR_NUMBER me;
    GetCurrentProcessorNumberEx(&me);
    u32 mine = 0;
    for (u32 c = 0; c < ncores; c++) if (cores[c].Group == me.Group && (cores[c].Mask >> me.Number & 1)) mine = c;
    u32 n = 0;
    for (u32 i = 1; i <= ncores && n < cap; i++) out[n++] = cores[(mine + i) % ncores];
    return n;
}

typedef struct LanePool {
    void *handle;
    u32   threads;
} LanePool;

LanePool lane_pool_create(LaneArena *a, u32 threads) {
    (void)a;
    if (!threads) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        threads = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1;
    }
    Pool *p = _aligned_malloc(sizeof *p, 64);
    memset(p, 0, sizeof *p);
    InitializeSRWLock(&p->fail_lock);
    p->count = threads;   // workers[0] is the calling thread
    p->workers = _aligned_malloc(sizeof(Worker) * threads, 64);
    memset(p->workers, 0, sizeof(Worker) * threads);
    GROUP_AFFINITY cores[512];
    u32 ncores = core_order(cores, 512);
    for (u32 i = 0; i < threads; i++) {
        p->workers[i].index = i;
        p->workers[i].pool = p;
        if (!i) continue;
        p->workers[i].thread = CreateThread(NULL, 16 << 20, worker_main, &p->workers[i], STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
        // One physical core per worker (either of its SMT siblings), the calling
        // thread's core last: left alone, Windows tends to put two busy threads
        // on the siblings of one preferred core, at about 0.65 the speed each.
        if (ncores) SetThreadGroupAffinity(p->workers[i].thread, &cores[(i - 1) % ncores], NULL);
    }
    g_pool = p;
    return (LanePool){ p, threads };
}

// cpu.dispatch: every workgroup of the grid, on the pool's threads and the
// calling one. A failure is copied into the caller's context.
void lane_dispatch(LaneCtx *caller, const LaneDispatch *j) {
    Pool *p = j->pool ? (Pool *)j->pool : g_pool;
    if (!p) { LaneArena none = { 0 }; lane_pool_create(&none, 0); p = g_pool; }
    u32 group_lanes = j->group[0] * j->group[1] * j->group[2];
    for (u32 d = 0; d < 3; d++) p->group_count[d] = (j->count[d] + j->group[d] - 1) / j->group[d];
    u32 total = p->group_count[0] * p->group_count[1] * p->group_count[2];
    if (!total) return;
    p->job = j;
    p->total_groups = total;
    p->group_lanes = group_lanes;
    p->gangs = (group_lanes + LANE_CPU_LANES - 1) / LANE_CPU_LANES;
    if (j->barrier && p->gangs > 64) {
        fprintf(stderr, "error: a workgroup of more than 64 gangs with group_barrier\n");
        ExitProcess(101);
    }
    if (p->gangs > p->gang_cap) {
        free(p->gang_local);
        free(p->gang_mask);
        p->gang_local = malloc(sizeof *p->gang_local * p->gangs);
        p->gang_mask = malloc(sizeof *p->gang_mask * p->gangs);
        p->gang_cap = p->gangs;
    }
    for (u32 g = 0; g < p->gangs; g++) {
        for (u32 l = 0; l < LANE_CPU_LANES; l++) {
            u32 linear = g * LANE_CPU_LANES + l;
            p->gang_local[g][0][l] = linear % j->group[0];
            p->gang_local[g][1][l] = (linear / j->group[0]) % j->group[1];
            p->gang_local[g][2][l] = linear / (j->group[0] * j->group[1]);
            p->gang_mask[g][l] = linear < group_lanes ? 0xFFFFFFFFu : 0;
        }
    }
    // About 64 chunks per thread: uneven work (one region of the grid far
    // costlier than another) still balances, with few atomics. Helpers only
    // for chunks there are.
    p->chunk = total / (p->count * 64);
    if (!p->chunk) p->chunk = 1;
    p->chunks = (total + p->chunk - 1) / p->chunk;
    // Threads: at most one per chunk, and one per 1024 lanes of work (a small
    // dispatch costs more to share than to run; every waiting helper is one
    // the OS may have descheduled).
    u32 helpers = p->count - 1;
    if (helpers > p->chunks - 1) helpers = p->chunks - 1;
    u64 by_size = (u64)total * group_lanes / 1024;
    if (helpers > by_size) helpers = by_size ? (u32)by_size - 1 : 0;
    p->next_chunk = 0;
    p->done = 0;
    p->fail_group = LONG_MAX;
    p->generation++;
    for (u32 i = 1; i <= helpers; i++) {
        Worker *w = &p->workers[i];
        InterlockedExchange64(&w->go, p->generation);   // a full barrier, then: is it asleep?
        if (w->sleeping) WakeByAddressSingle((void *)&w->go);
    }
    work(p, &p->workers[0]);
    for (u32 spins = 0; (u32)p->done < helpers; spins++) {
        _mm_pause();
        if (spins > 100000) SwitchToThread();   // a helper was descheduled: let it run
    }
    if (p->fail_group != LONG_MAX) {
        LaneCtx f = p->failure;
        caller->failed = f.failed;
        caller->fail_where = f.fail_where;
        caller->fail_lane = f.fail_lane;
        caller->fail_a = f.fail_a;
        caller->fail_b = f.fail_b;
    }
}

// ---------------------------------------------------------------------------
// Entry

// The Lane frames of the crashed thread, from the unwind tables and the PDB
// next to the executable (lane build links one): the innermost 16, and for a
// deeper stack (a runaway recursion) a count and the outermost 4.
static void print_lane_backtrace(const CONTEXT *crash) {
    HANDLE proc = GetCurrentProcess();
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_DEFERRED_LOADS | SYMOPT_FAIL_CRITICAL_ERRORS);
    if (!SymInitialize(proc, NULL, TRUE)) return;
    CONTEXT ctx = *crash;
    STACKFRAME64 fr;
    memset(&fr, 0, sizeof fr);
    fr.AddrPC.Offset = ctx.Rip;
    fr.AddrStack.Offset = ctx.Rsp;
    fr.AddrFrame.Offset = ctx.Rbp;
    fr.AddrPC.Mode = fr.AddrStack.Mode = fr.AddrFrame.Mode = AddrModeFlat;
    enum { INNER = 16, OUTER = 4 };
    static char outer[OUTER][600];   // the last frames seen, a ring
    u64 frames = 0, lane_frames = 0;
    union { SYMBOL_INFO info; char buf[sizeof(SYMBOL_INFO) + 256]; } sym;
    while (frames < 1000000 && StackWalk64(IMAGE_FILE_MACHINE_AMD64, proc, GetCurrentThread(), &fr, &ctx, NULL,
                                           SymFunctionTableAccess64, SymGetModuleBase64, NULL)) {
        DWORD64 pc = fr.AddrPC.Offset;
        if (!pc) break;
        DWORD64 at = frames++ ? pc - 1 : pc;   // a return address: the call is just before it
        IMAGEHLP_LINE64 line;
        memset(&line, 0, sizeof line);
        line.SizeOfStruct = sizeof line;
        DWORD col;
        if (!SymGetLineFromAddr64(proc, at, &col, &line) || !line.FileName) continue;
        size_t fl = strlen(line.FileName);
        if (fl < 5 || _stricmp(line.FileName + fl - 5, ".lane") != 0) continue;   // runtime and C library frames
        memset(&sym, 0, sizeof sym);
        sym.info.SizeOfStruct = sizeof(SYMBOL_INFO);
        sym.info.MaxNameLen = 255;
        DWORD64 disp;
        const char *name = SymFromAddr(proc, at, &disp, &sym.info) ? sym.info.Name : "?";
        if (strcmp(name, "lane_main") == 0) name = "main";
        char text[600];
        snprintf(text, sizeof text, "  at %s (%s:%lu)\n", name, line.FileName, line.LineNumber);
        if (lane_frames < INNER) fputs(text, stderr);
        else memcpy(outer[(lane_frames - INNER) % OUTER], text, sizeof text);
        lane_frames++;
    }
    if (lane_frames > INNER) {
        u64 rest = lane_frames - INNER, shown = rest < OUTER ? rest : OUTER;
        if (rest > shown) fprintf(stderr, "  ... %llu more frames\n", (unsigned long long)(rest - shown));
        for (u64 k = rest - shown; k < rest; k++) fputs(outer[k % OUTER], stderr);
    }
    SymCleanup(proc);
}

static LONG WINAPI on_crash(EXCEPTION_POINTERS *e) {
    fflush(stdout);
    DWORD code = e->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_STACK_OVERFLOW) fprintf(stderr, "error: stack overflow (calls nested too deep)\n");
    else fprintf(stderr, "error: the program crashed (exception 0x%08lx at %p)\n", (unsigned long)code, e->ExceptionRecord->ExceptionAddress);
    print_lane_backtrace(e->ContextRecord);
    fflush(stderr);
    ExitProcess(101);
}

// Stack kept for the crash report after a stack overflow.
static void guarantee_stack(void) {
    ULONG size = 256 * 1024;
    SetThreadStackGuarantee(&size);
}

#ifdef __clang__
__attribute__((target("xsave")))
#endif
static int has_avx2(void) {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    int osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, fma = (r[2] >> 12) & 1;
    if (!osxsave || !avx || !fma) return 0;
    if ((_xgetbv(0) & 6) != 6) return 0;   // the OS saves ymm registers
    __cpuidex(r, 7, 0);
    int avx2 = (r[1] >> 5) & 1, bmi1 = (r[1] >> 3) & 1;
    __cpuid(r, 0x80000001);
    int lzcnt = (r[2] >> 5) & 1;
    return avx2 && bmi1 && lzcnt;
}

// A library (lane build's dll outputs) has a runtime of its own: the floating-point
// modes main sets up for an executable, for this module's helpers. The host keeps
// its threads, crash report and control register.
BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID reserved) {
    (void)module;
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        g_csr_default = _mm_getcsr() & ~0x8040u;
        g_csr_ftz = g_csr_default | 0x8040u;
    }
    return TRUE;
}

int main(void) {
    if (!has_avx2()) {
        fprintf(stderr, "error: this program needs an x86-64 CPU with AVX2 (Haswell or newer)\n");
        return 101;
    }
    SetUnhandledExceptionFilter(on_crash);
    guarantee_stack();
    g_csr_default = _mm_getcsr() & ~0x8040u;
    g_csr_ftz = g_csr_default | 0x8040u;   // f32: flush denormals, as Lane computes them
    _mm_setcsr(g_csr_ftz);
    LaneCtx ctx;
    ctx_init(&ctx);
    u32 mask[LANE_CPU_LANES];
    for (u32 i = 0; i < LANE_CPU_LANES; i++) mask[i] = 0xFFFFFFFFu;
    int32_t ret = 0;
    lane_main(NULL, (u8 *)&ret, &ctx, (u8 *)mask);
    fflush(stdout);
    if (ctx.failed) {
        report_failure(&ctx);
        return 101;
    }
    return ret;
}

// fail_where is the interpreter's message as a printf format (with the source
// location): bounds take index, length and lane; an expect in SPMD code takes the lane.
static void report_failure(LaneCtx *ctx) {
    fputs("error: ", stderr);
    const char *fmt = ctx->fail_where ? ctx->fail_where : "the program failed";
    if (ctx->failed == LANE_FAIL_BOUNDS) fprintf(stderr, fmt, (unsigned long long)ctx->fail_a, (unsigned long long)ctx->fail_b, ctx->fail_lane);
    else fprintf(stderr, fmt, ctx->fail_lane);
    fputs("\n", stderr);
}
