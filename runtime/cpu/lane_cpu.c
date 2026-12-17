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
#include <immintrin.h>

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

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

// ---------------------------------------------------------------------------
// std.io

typedef struct LaneStr {
    const char *ptr;
    u64         len;
} LaneStr;

void lane_print(LaneStr *s) { fwrite(s->ptr, 1, (size_t)s->len, stdout); }
void lane_print_i64(int64_t v) { printf("%lld", (long long)v); }
void lane_print_u64(u64 v) { printf("%llu", (unsigned long long)v); }
void lane_print_f64(double v) { NH_DEFAULT_CSR(printf("%.9g", v)); }   // DAZ would print a denormal as 0

// ---------------------------------------------------------------------------
// Fibers: the gangs of one workgroup on one thread

typedef struct GangFiber {
    void *fiber;
    int   done;
    u32   gang;
    struct Worker *w;
} GangFiber;

typedef struct Worker {
    HANDLE     thread;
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
    Worker             *workers;
    u32                 count;          // worker threads, besides the caller
    SRWLOCK             lock;
    CONDITION_VARIABLE  wake, done;
    u64                 generation;     // bumped for each dispatch
    const LaneDispatch *job;
    u32                 group_count[3], total_groups, gangs, group_lanes;
    volatile LONG       next_group;
    volatile LONG       busy;           // workers still on the current job
    volatile LONG       stop;           // a gang failed: take no more groups
    LaneCtx             failure;
    volatile LONG       has_failure;
    // Per gang slot of a workgroup, computed once per dispatch: local ids and the mask.
    u32               (*gang_local)[3][LANE_CPU_LANES];
    u32               (*gang_mask)[LANE_CPU_LANES];
    u32                 gang_cap;
} Pool;

static Pool *g_pool;   // the pool cpu.dispatch uses (the last one created)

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
    for (u32 d = 0; d < 3; d++) {
        ctx->group_id[d] = group_id[d];
        ctx->group_count[d] = p->group_count[d];
        __m256i local = _mm256_loadu_si256((const __m256i *)p->gang_local[gang][d]);
        _mm256_storeu_si256((__m256i *)ctx->local_id[d], local);
        _mm256_storeu_si256((__m256i *)ctx->global_id[d], _mm256_add_epi32(local, _mm256_set1_epi32((int)(group_id[d] * j->group[d]))));
    }
    _mm256_storeu_si256((__m256i *)w->masks[slot], _mm256_loadu_si256((const __m256i *)p->gang_mask[gang]));
    _mm256_zeroupper();
}

static void record_failure(Pool *p, LaneCtx *ctx) {
    if (InterlockedCompareExchange(&p->has_failure, 1, 0) == 0) p->failure = *ctx;
    InterlockedExchange(&p->stop, 1);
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
        for (u32 g = 0; g < p->gangs; g++) {
            gang_setup(p, w, 0, g, group_id);
            j->fn(j->args, NULL, &w->ctx[0], (u8 *)w->masks[0]);
            if (w->ctx[0].failed) { record_failure(p, &w->ctx[0]); return; }
        }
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
        if (w->ctx[g].failed) { record_failure(p, &w->ctx[g]); break; }
    }
}

// Takes groups until none are left (or one failed).
static void work(Pool *p, Worker *w) {
    if (p->job->shared_size > w->shared_cap) {
        free(w->shared);
        w->shared = calloc(1, p->job->shared_size);
        w->shared_cap = p->job->shared_size;
    }
    if (!p->job->shared_size) { free(w->shared); w->shared = NULL; w->shared_cap = 0; }
    if (p->job->barrier && !w->main_fiber) w->main_fiber = ConvertThreadToFiberEx(NULL, FIBER_FLAG_FLOAT_SWITCH);
    for (;;) {
        if (p->stop) return;
        LONG gi = InterlockedIncrement(&p->next_group) - 1;
        if ((u32)gi >= p->total_groups) return;
        run_group(p, w, (u32)gi);
    }
}

static DWORD WINAPI worker_main(void *arg) {
    Worker *w = arg;
    Pool *p = w->pool;
    _mm_setcsr(g_csr_ftz);
    u64 seen = 0;
    for (;;) {
        AcquireSRWLockExclusive(&p->lock);
        while (p->generation == seen) SleepConditionVariableSRW(&p->wake, &p->lock, INFINITE, 0);
        seen = p->generation;
        ReleaseSRWLockExclusive(&p->lock);
        work(p, w);
        AcquireSRWLockExclusive(&p->lock);
        if (--p->busy == 0) WakeAllConditionVariable(&p->done);
        ReleaseSRWLockExclusive(&p->lock);
    }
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
    Pool *p = calloc(1, sizeof *p);
    InitializeSRWLock(&p->lock);
    InitializeConditionVariable(&p->wake);
    InitializeConditionVariable(&p->done);
    p->count = threads;   // workers[0] is the calling thread
    p->workers = calloc(threads, sizeof(Worker));
    for (u32 i = 0; i < threads; i++) {
        p->workers[i].index = i;
        p->workers[i].pool = p;
        if (i) p->workers[i].thread = CreateThread(NULL, 16 << 20, worker_main, &p->workers[i], STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    }
    g_pool = p;
    return (LanePool){ p, threads };
}

// cpu.dispatch: every workgroup of the grid, on the pool's threads and the
// calling one. A failure is copied into the caller's context.
void lane_dispatch(LaneCtx *caller, const LaneDispatch *j) {
    Pool *p = g_pool;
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
    p->next_group = 0;
    p->stop = 0;
    p->has_failure = 0;
    AcquireSRWLockExclusive(&p->lock);
    p->busy = (LONG)(p->count - 1);
    p->generation++;
    WakeAllConditionVariable(&p->wake);
    ReleaseSRWLockExclusive(&p->lock);
    work(p, &p->workers[0]);
    AcquireSRWLockExclusive(&p->lock);
    while (p->busy) SleepConditionVariableSRW(&p->done, &p->lock, INFINITE, 0);
    ReleaseSRWLockExclusive(&p->lock);
    if (p->has_failure) {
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

static LONG WINAPI on_crash(EXCEPTION_POINTERS *e) {
    fprintf(stderr, "error: the program crashed (exception 0x%08lx at %p)\n", (unsigned long)e->ExceptionRecord->ExceptionCode,
            e->ExceptionRecord->ExceptionAddress);
    fflush(stderr);
    ExitProcess(101);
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

int main(void) {
    if (!has_avx2()) {
        fprintf(stderr, "error: this program needs an x86-64 CPU with AVX2 (Haswell or newer)\n");
        return 101;
    }
    SetUnhandledExceptionFilter(on_crash);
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
        // fail_where is the interpreter's message as a printf format (with
        // the source location): bounds take index, length and lane; an
        // expect in SPMD code takes the lane.
        fputs("error: ", stderr);
        const char *fmt = ctx.fail_where ? ctx.fail_where : "the program failed";
        if (ctx.failed == LANE_FAIL_BOUNDS) fprintf(stderr, fmt, (unsigned long long)ctx.fail_a, (unsigned long long)ctx.fail_b, ctx.fail_lane);
        else fprintf(stderr, fmt, ctx.fail_lane);
        fputs("\n", stderr);
        return 101;
    }
    return ret;
}
